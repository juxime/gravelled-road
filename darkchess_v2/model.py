"""Full-board V2: a deep edge-aware square GNN followed by a square-wise GRU.

The graph is static geometry; dynamic edges use only masked observations.
Private recurrent memories belong to one player in one game and update once
per observation event, including immediately after that player's own move.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .encoding import ACTION_DIM, FEATURE_DIM, SQUARES

EDGE_DIM = 22


@dataclass(frozen=True)
class ModelConfig:
    hidden_dim: int = 128
    heads: int = 8
    layers: int = 4
    query_chunk_size: int = 16
    checkpoint_gnn: bool = True

    def __post_init__(self):
        for field in ("hidden_dim", "heads", "layers", "query_chunk_size"):
            value = getattr(self, field)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{field} must be a positive integer.")
        if self.hidden_dim % self.heads:
            raise ValueError("hidden_dim must be divisible by heads.")


def _geometry():
    edges = torch.zeros(SQUARES, SQUARES, 16)
    paths = torch.zeros(SQUARES, SQUARES, SQUARES)
    mask = torch.zeros(SQUARES, SQUARES, dtype=torch.bool)
    for source in range(SQUARES):
        sx, sy = source % 8, source // 8
        for target in range(SQUARES):
            dx, dy = target % 8 - sx, target // 8 - sy
            ax, ay = abs(dx), abs(dy)
            same = source == target
            straight = not same and (dx == 0 or dy == 0)
            diagonal = not same and ax == ay
            knight = sorted((ax, ay)) == [1, 2]
            king = max(ax, ay) == 1
            edges[source, target] = torch.tensor([
                dx / 7, dy / 7, max(ax, ay) / 7, ax / 7, ay / 7,
                same, straight, diagonal, knight, king,
                dx == 0 and dy == 1, dx == 0 and dy == -1,
                ax == 1 and dy == 1, ax == 1 and dy == -1,
                dx == 0 and dy == 2, dx == 0 and dy == -2,
            ], dtype=torch.float32)
            mask[source, target] = same or straight or diagonal or knight
            if straight or diagonal:
                step_x = (dx > 0) - (dx < 0)
                step_y = (dy > 0) - (dy < 0)
                for step in range(1, max(ax, ay)):
                    paths[source, target, (sy + step * step_y) * 8 + sx + step * step_x] = 1.0
    return edges, paths, mask


class EdgeGATv2(nn.Module):
    """Dynamic directed attention; edge features affect scores and messages."""

    def __init__(self, width: int, heads: int, query_chunk_size: int):
        super().__init__()
        self.heads, self.head_width = heads, width // heads
        self.query_chunk_size = query_chunk_size
        self.query = nn.Linear(width, width, bias=False)
        self.key = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, width, bias=False)
        self.edge = nn.Linear(EDGE_DIM, width, bias=False)
        self.edge_value = nn.Linear(EDGE_DIM, width, bias=False)
        self.attention = nn.Parameter(torch.empty(heads, self.head_width))
        nn.init.xavier_uniform_(self.attention)
        self.output = nn.Linear(width, width)
        self.norm1 = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, width * 4), nn.SiLU(), nn.Linear(width * 4, width))
        self.norm2 = nn.LayerNorm(width)

    def forward(self, nodes: torch.Tensor, edges: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        batch, count, width = nodes.shape
        def heads(tensor):
            return tensor.view(batch, count, self.heads, self.head_width).transpose(1, 2)
        q, k, v = heads(self.query(nodes)), heads(self.key(nodes)), heads(self.value(nodes))
        chunks = []
        for start in range(0, count, self.query_chunk_size):
            end = min(count, start + self.query_chunk_size)
            shape = (batch, end - start, count, self.heads, self.head_width)
            edge = self.edge(edges[:, start:end]).view(shape).permute(0, 3, 1, 2, 4)
            scores = (F.leaky_relu(q[:, :, start:end, None] + k[:, :, None] + edge, 0.2)
                      * self.attention[None, :, None, None]).sum(-1)
            scores = scores.masked_fill(~mask[None, None, start:end], torch.finfo(scores.dtype).min)
            attention = torch.softmax(scores, dim=-1)
            edge_values = self.edge_value(edges[:, start:end]).view(shape).permute(0, 3, 1, 2, 4)
            messages = torch.matmul(attention, v) + (attention[..., None] * edge_values).sum(-2)
            chunks.append(messages.transpose(1, 2).reshape(batch, end - start, width))
        nodes = self.norm1(nodes + self.output(torch.cat(chunks, dim=1)))
        return self.norm2(nodes + self.ff(nodes))


class Model(nn.Module):
    """Actor/critic with a caller-owned private [batch,64,width] memory."""

    def __init__(self, config: ModelConfig | None = None):
        super().__init__()
        self.config = config or ModelConfig()
        width = self.config.hidden_dim
        self.input = nn.Linear(FEATURE_DIM, width)
        self.memory_input = nn.Linear(width, width, bias=False)
        self.blocks = nn.ModuleList([EdgeGATv2(width, self.config.heads, self.config.query_chunk_size)
                                     for _ in range(self.config.layers)])
        self.memory_cell = nn.GRUCell(width, width)
        geometry, paths, mask = _geometry()
        self.register_buffer("geometry", geometry, persistent=False)
        self.register_buffer("paths", paths, persistent=False)
        self.register_buffer("square_mask", mask, persistent=False)
        self.global_pool = nn.Linear(width, 1)
        self.policy_source = nn.Linear(width, width, bias=False)
        self.policy_target = nn.Linear(width, width, bias=False)
        self.policy_edge = nn.Linear(EDGE_DIM, width, bias=False)
        self.policy_global = nn.Linear(width, width, bias=False)
        self.policy_output = nn.Sequential(nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 5))
        self.value_head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))
        nn.init.orthogonal_(self.policy_output[-1].weight, gain=0.01)
        nn.init.zeros_(self.policy_output[-1].bias)

    def initial_memory(self, batch: int, device=None, dtype=None) -> torch.Tensor:
        if not isinstance(batch, int) or isinstance(batch, bool) or batch <= 0:
            raise ValueError("batch must be a positive integer.")
        parameter = self.input.weight
        return torch.zeros(batch, SQUARES, self.config.hidden_dim,
                           device=parameter.device if device is None else device,
                           dtype=parameter.dtype if dtype is None else dtype)

    def _edges(self, features: torch.Tensor) -> torch.Tensor:
        batch = features.shape[0]
        visible = features[:, :, 13]
        occupied = visible - features[:, :, 0]
        paths = self.paths.to(dtype=features.dtype)
        unknown_between = torch.einsum("ijk,bk->bij", paths, 1.0 - visible) / 6.0
        occupied_between = torch.einsum("ijk,bk->bij", paths, occupied) / 6.0
        dynamic = torch.stack((visible[:, :, None].expand(-1, -1, SQUARES),
                               visible[:, None, :].expand(-1, SQUARES, -1),
                               unknown_between, occupied_between,
                               features[:, None, :, 14].expand(-1, SQUARES, -1),
                               features[:, None, :, 15].expand(-1, SQUARES, -1)), dim=-1)
        return torch.cat((self.geometry.to(dtype=features.dtype)[None].expand(batch, -1, -1, -1), dynamic), dim=-1)

    def _score_moves(self, nodes, edges, global_context):
        source, target = self.policy_source(nodes), self.policy_target(nodes)
        context = self.policy_global(global_context)[:, None, None]
        chunks = []
        for start in range(0, SQUARES, self.config.query_chunk_size):
            end = min(SQUARES, start + self.config.query_chunk_size)
            src, dst = source[:, start:end, None], target[:, None]
            pair = src + dst + src * dst / math.sqrt(self.config.hidden_dim)
            pair = pair + self.policy_edge(edges[:, start:end]) + context
            chunks.append(self.policy_output(pair))
        return torch.cat(chunks, dim=1).reshape(nodes.shape[0], ACTION_DIM)

    def _score_candidates(self, nodes, edges, global_context, action_ids):
        """Apply the existing joint policy head only at requested actions.

        IDs use the same source/target/promotion flattening as the dense head.
        Repeated IDs and multiple promotions of a pair retain their supplied
        order. Gather rejects out-of-range IDs without a GPU-to-CPU query.
        """
        source, target = self.policy_source(nodes), self.policy_target(nodes)
        pairs = torch.div(action_ids, 5, rounding_mode='floor')
        sources = torch.div(pairs, SQUARES, rounding_mode='floor')
        targets = pairs.remainder(SQUARES)
        width = self.config.hidden_dim
        src = source.gather(1, sources[..., None].expand(-1, -1, width))
        dst = target.gather(1, targets[..., None].expand(-1, -1, width))
        pair_edges = edges.flatten(1, 2).gather(1, pairs[..., None].expand(-1, -1, EDGE_DIM))
        pair = src + dst + src * dst / math.sqrt(width)
        pair = pair + self.policy_edge(pair_edges) + self.policy_global(global_context)[:, None]
        return self.policy_output(pair).gather(-1, action_ids.remainder(5)[..., None]).squeeze(-1)

    def forward(self, features: torch.Tensor, memory: torch.Tensor | None = None,
                *, action_ids: torch.Tensor | None = None):
        """Return dense action logits, or [batch,K] logits for supplied IDs.

        Candidate scoring changes only policy decoding. Every observation
        still passes through all graph layers and the recurrent memory update.
        """
        if features.ndim != 3 or features.shape[1:] != (SQUARES, FEATURE_DIM) or not features.is_floating_point():
            raise ValueError(f"Expected floating features [batch,64,{FEATURE_DIM}].")
        batch = features.shape[0]
        if action_ids is not None:
            if (action_ids.ndim != 2 or action_ids.shape[0] != batch or action_ids.shape[1] == 0
                    or action_ids.dtype != torch.long or action_ids.device != features.device):
                raise ValueError("Action IDs must be a nonempty long [batch,K] tensor on the features device.")
        if memory is None:
            memory = self.initial_memory(batch, features.device, features.dtype)
        if memory.shape != (batch, SQUARES, self.config.hidden_dim):
            raise ValueError("Unexpected recurrent memory shape.")
        if memory.device != features.device:
            raise ValueError("Features and private memory must be on the same device.")
        edges = self._edges(features)
        nodes = self.input(features) + self.memory_input(memory)
        use_checkpoint = self.training and torch.is_grad_enabled() and self.config.checkpoint_gnn
        for block in self.blocks:
            if use_checkpoint:
                nodes = checkpoint(block, nodes, edges, self.square_mask, use_reentrant=False)
            else:
                nodes = block(nodes, edges, self.square_mask)
        new_memory = self.memory_cell(nodes.reshape(-1, self.config.hidden_dim),
                                      memory.reshape(-1, self.config.hidden_dim)).reshape(batch, SQUARES, -1)
        weights = torch.softmax(self.global_pool(new_memory), dim=1)
        global_context = (weights * new_memory).sum(dim=1)
        if action_ids is not None:
            if use_checkpoint:
                logits = checkpoint(self._score_candidates, new_memory, edges, global_context,
                                    action_ids, use_reentrant=False)
            else:
                logits = self._score_candidates(new_memory, edges, global_context, action_ids)
        elif use_checkpoint:
            logits = checkpoint(self._score_moves, new_memory, edges, global_context, use_reentrant=False)
        else:
            logits = self._score_moves(new_memory, edges, global_context)
        value = self.value_head(global_context).squeeze(-1)
        return logits, value, new_memory
