"""Player-private full-board encoding, independent of referee action numbering.

All square indices run a1, b1, ..., h8, for both colors. Unknown squares must be
marked '?' (not '.'). No function accepts a true board, FEN, or referee object.
The adapter owns the information boundary when it constructs PrivateObservation.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Iterable

import numpy as np

BOARD_SIZE = 8
SQUARES = 64
FEATURE_DIM = 44
ACTION_DIM = SQUARES * SQUARES * 5
PIECE_CATEGORIES = ".PNBRQKpnbrqk"
PIECE_INDEX = {piece: index for index, piece in enumerate(PIECE_CATEGORIES)}
PROMOTIONS = ("", "q", "r", "b", "n")
_MOVE = re.compile(r"[a-h][1-8][a-h][1-8][qrbn]?\Z")
_OPENING = tuple("RNBQKBNR" + "P" * 8 + "." * 32 + "p" * 8 + "rnbqkbnr")


@dataclass(frozen=True)
class PrivateObservation:
    """An already-masked observation, including only this player's legal moves.

    Legal moves are empty on the opponent's turn. A native environment with a
    different action vocabulary maps its exposed action IDs to UCI at its adapter
    boundary. The standard opening is public, but later hidden moves are not.
    """

    board: tuple[str, ...]
    color: str
    turn: str
    legal_moves: tuple[str, ...]
    ply: int

    def __post_init__(self):
        if self.color not in ("white", "black") or self.turn not in ("white", "black"):
            raise ValueError("Colors must be 'white' or 'black'.")
        if len(self.board) != SQUARES or any(p not in PIECE_CATEGORIES + "?" or len(p) != 1 for p in self.board):
            raise ValueError("Expected exactly 64 masked occupancy characters.")
        if not isinstance(self.ply, int) or isinstance(self.ply, bool) or self.ply < 0:
            raise ValueError("ply must be a nonnegative integer.")
        if self.color != self.turn and self.legal_moves:
            raise ValueError("Only the mover receives a legal-action list.")
        ids = legal_action_ids(self.legal_moves)
        if len(ids) != len(set(ids.tolist())):
            raise ValueError("Duplicate legal actions.")


def square_index(square: str) -> int:
    if not isinstance(square, str) or not re.fullmatch(r"[a-h][1-8]", square):
        raise ValueError("Square must be a1 through h8.")
    return (int(square[1]) - 1) * BOARD_SIZE + ord(square[0]) - ord("a")


def square_name(index: int) -> str:
    if not isinstance(index, (int, np.integer)) or isinstance(index, (bool, np.bool_)) or not 0 <= index < SQUARES:
        raise ValueError("Square index must be in [0,64).")
    return chr(ord("a") + int(index) % BOARD_SIZE) + str(int(index) // BOARD_SIZE + 1)


def action_id(move: str) -> int:
    """Map UCI to a dense ID; a mapping is not a claim that the move is legal."""
    if not isinstance(move, str) or not _MOVE.fullmatch(move):
        raise ValueError("Expected a lowercase 8x8 UCI move.")
    return (square_index(move[:2]) * SQUARES + square_index(move[2:4])) * 5 + PROMOTIONS.index(move[4:])


def action_uci(index: int) -> str:
    if not isinstance(index, (int, np.integer)) or isinstance(index, (bool, np.bool_)) or not 0 <= index < ACTION_DIM:
        raise ValueError("Action ID must be in [0,20480).")
    pair, promotion = divmod(int(index), 5)
    source, target = divmod(pair, SQUARES)
    return square_name(source) + square_name(target) + PROMOTIONS[promotion]


def legal_action_ids(moves: Iterable[str]) -> np.ndarray:
    """IDs in the same order as an adapter's external legal-move list."""
    return np.asarray([action_id(move) for move in moves], dtype=np.int64)


def legal_mask(observation: PrivateObservation) -> np.ndarray:
    mask = np.zeros(ACTION_DIM, dtype=np.bool_)
    mask[legal_action_ids(observation.legal_moves)] = True
    return mask


def encode_observation(observation: PrivateObservation, event_move: str | None = None,
                       event_kind: str = "initial", public_initial_position: bool = True) -> np.ndarray:
    """Encode one private observation event, once per player after every ply.

    Channels: 0:13 visible occupancy; 13 visible; 14 own piece; 15 enemy;
    16:18 absolute file/rank; 18 observer White; 19 observer to move; 20 log ply;
    21:34 public standard opening at the initial event only; 34:37 event kind;
    37:39 own move source/destination; 39:44 own promotion category.

    Use public_initial_position=False for arbitrary/custom start positions.
    Event kind 'opponent' never accepts the opponent's hidden move notation.
    """
    if not isinstance(observation, PrivateObservation):
        raise TypeError("Expected a PrivateObservation, never a referee object.")
    if event_kind not in ("initial", "own", "opponent"):
        raise ValueError("Unknown observation event kind.")
    if event_move is not None and event_kind != "own":
        raise ValueError("Only this player's own action may enter the encoder.")
    if event_kind == "own" and event_move is None:
        raise ValueError("An own-action event requires the player's known move.")
    features = np.zeros((SQUARES, FEATURE_DIM), dtype=np.float32)
    white = observation.color == "white"
    for square, piece in enumerate(observation.board):
        if piece != "?":
            features[square, PIECE_INDEX[piece]] = 1.0
            features[square, 13] = 1.0
            if piece != ".":
                features[square, 14 if piece.isupper() == white else 15] = 1.0
        features[square, 16] = square % BOARD_SIZE / 7.0
        features[square, 17] = square // BOARD_SIZE / 7.0
    features[:, 18] = float(white)
    features[:, 19] = float(observation.color == observation.turn)
    features[:, 20] = math.log1p(observation.ply) / math.log(10001.0)
    if public_initial_position and observation.ply == 0 and event_kind == "initial":
        for square, piece in enumerate(_OPENING):
            features[square, 21 + PIECE_INDEX[piece]] = 1.0
    features[:, 34 + ("initial", "own", "opponent").index(event_kind)] = 1.0
    if event_move is not None:
        pair, promotion = divmod(action_id(event_move), 5)
        source, target = divmod(pair, SQUARES)
        features[source, 37] = 1.0
        features[target, 38] = 1.0
        features[:, 39 + promotion] = 1.0
    return features
