#!/usr/bin/env python3
"""Offline privileged-teacher imitation; student inputs remain native fog observations."""
import argparse
import copy
import ctypes as C
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import struct
import subprocess
import time

import chess
import chess.engine
import chess.pgn
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from evaluate_darkchess_paragons import atomic_json, digest

ROOT = Path(__file__).resolve().parents[1]
ACTIONS, OBS, IGNORE = 4673, 899, -100


class Native:
    def __init__(self):
        target = ROOT/'build/darkchess_offline.so'
        target.parent.mkdir(exist_ok=True)
        sources = [ROOT/'scripts/darkchess_offline_bridge.c',
                   ROOT/'ocean/darkchess/rules.h', ROOT/'ocean/darkchess/reconstruction.h']
        if not target.exists() or target.stat().st_mtime < max(p.stat().st_mtime for p in sources):
            subprocess.run(['gcc', '-std=c11', '-O2', '-shared', '-fPIC', '-I.',
                str(sources[0]), '-lm', '-o', str(target)], cwd=ROOT, check=True)
        self.lib = C.CDLL(str(target))
        ptr, integer = C.c_void_p, C.c_int
        signatures = dict(offline_new=([], ptr), offline_free=([ptr], None),
            offline_done=([ptr], integer), offline_turn=([ptr], integer),
            offline_winner=([ptr], integer),
            offline_observe=([ptr, integer, C.c_void_p, C.c_void_p], None),
            offline_moves=([ptr, C.c_void_p, C.c_void_p], integer),
            offline_step=([ptr, integer], integer))
        for name, (args, result) in signatures.items():
            fn = getattr(self.lib, name)
            fn.argtypes, fn.restype = args, result

    def observe(self, game, color):
        obs, targets = np.zeros(OBS, np.float32), np.zeros(64, np.uint8)
        self.lib.offline_observe(game, color, obs.ctypes.data, targets.ctypes.data)
        targets = targets.astype(np.int64)
        targets[targets == 255] = IGNORE
        return obs, targets

    def moves(self, game):
        actions, ucis = (C.c_int*256)(), C.create_string_buffer(6*256)
        count = self.lib.offline_moves(game, actions, ucis)
        return {ucis.raw[6*i:6*i+6].split(b'\0')[0].decode(): actions[i] for i in range(count)}


def read_games(path):
    """Accept exported complete PGNs; retain only prefixes valid in our rules."""
    native, games, seen = Native(), [], set()
    stats = dict(chapters=0, duplicate_chapters=0, unsupported_starts=0, parse_errors=0,
                 truncated_at_our_terminal=0, incompatible_moves=0, plies=0)
    with path.open() as stream:
        while (record := chess.pgn.read_game(stream)) is not None:
            stats['chapters'] += 1
            if record.errors:
                stats['parse_errors'] += 1
            board = record.board()
            if board.fen() != chess.Board().fen():
                stats['unsupported_starts'] += 1
                continue  # Missing observation history would bias a recurrent learner.
            moves = list(record.mainline_moves())
            identity = hashlib.sha256(' '.join(m.uci() for m in moves).encode()).hexdigest()
            if not moves or identity in seen:
                stats['duplicate_chapters'] += 1
                continue
            seen.add(identity)
            # Split chapters of the same published match must stay in one fold.
            match = re.search(r'Game\s+(\d+)', record.headers.get('ChapterName', ''))
            group = record.headers.get('StudyName', '')+':'+match[1] if match else identity
            game, frames = native.lib.offline_new(), []
            prefix = []
            try:
                for move in moves:
                    if native.lib.offline_done(game):
                        stats['truncated_at_our_terminal'] += 1
                        break
                    legal = native.moves(game)
                    if move.uci() not in legal:
                        stats['incompatible_moves'] += 1
                        break
                    color = native.lib.offline_turn(game)
                    observations = {c: native.observe(game, c) for c in (1, -1)}
                    frame = dict(board=board.copy(stack=True), legal=legal, color=color,
                        human=legal[move.uci()], observations=observations, teacher=IGNORE)
                    if native.lib.offline_step(game, legal[move.uci()]) < 0:
                        raise ValueError('Native move changed during replay')
                    # A human may miss a capturable king; never imitate an
                    # immediate losing move under our chosen terminal rule.
                    if native.lib.offline_done(game) and native.lib.offline_winner(game) == -color:
                        stats['truncated_at_our_terminal'] += 1
                        break
                    frames.append(frame)
                    board.push(move)
                    prefix.append(move.uci())
                if frames:
                    games.append(dict(id=identity, group=group, frames=frames))
                    stats['plies'] += len(frames)
            finally:
                native.lib.offline_free(game)
    return games, stats


def prepare(args):
    folder = args.folder.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    if (folder/'manifest.json').exists():
        raise ValueError('Dataset already exists; use a new folder')
    games, stats = read_games(args.pgn)
    groups = sorted({g['group'] for g in games})
    random.Random(args.seed).shuffle(groups)
    if len(groups) < 3:
        raise ValueError('Need at least three independent games for held-out validation')
    heldout = set(groups[:max(1, round(len(groups)*.2))])
    eligible = [(i, j) for i, g in enumerate(games) for j, frame in enumerate(g['frames'])
                if frame['board'].is_valid() and any(chess.Move.from_uci(u) in frame['board'].legal_moves
                                                   for u in frame['legal'])]
    random.Random(args.seed).shuffle(eligible)
    eligible = eligible[:args.max_labels]
    teacher_id = hashlib.sha256(json.dumps(dict(engine=digest(args.engine), weights=digest(args.network),
        nodes=args.nodes, backend=args.backend, history=True), sort_keys=True).encode()).hexdigest()
    cache_path = folder/'teacher_cache.jsonl'
    cache = {}
    if cache_path.exists():
        cache = {r['key']: r for r in map(json.loads, cache_path.read_text().splitlines())}
    begun, labeled, failures = time.monotonic(), 0, 0
    engine = chess.engine.SimpleEngine.popen_uci([str(args.engine.resolve()),
        '--weights='+str(args.network.resolve()), '--backend='+args.backend, '--threads=1',
        '--minibatch-size=1', '--max-prefetch=0', '--nncache=1000'], timeout=30)
    try:
        for game_index, frame_index in eligible:
            if time.monotonic()-begun > args.seconds:
                break
            frame = games[game_index]['frames'][frame_index]
            board = frame['board']
            history = ' '.join(m.uci() for m in board.move_stack)
            key = hashlib.sha256((teacher_id+':'+history+':'+board.fen()).encode()).hexdigest()
            if key not in cache:
                valid = [chess.Move.from_uci(u) for u in frame['legal'] if chess.Move.from_uci(u) in board.legal_moves]
                try:
                    result = engine.play(board, chess.engine.Limit(nodes=args.nodes), root_moves=valid)
                except chess.engine.EngineError:
                    failures += 1
                    continue
                if result.move is None or result.move.uci() not in frame['legal']:
                    failures += 1
                    continue
                cache[key] = dict(key=key, teacher=teacher_id, fen=board.fen(),
                                  history=history, move=result.move.uci())
                with cache_path.open('a') as stream:
                    stream.write(json.dumps(cache[key])+'\n')
            frame['teacher'] = frame['legal'][cache[key]['move']]
            labeled += 1
    finally:
        engine.quit()
    sequences = []
    for game in games:
        for color in (1, -1):
            frames = game['frames']
            obs = np.stack([f['observations'][color][0] for f in frames])
            boards = np.stack([f['observations'][color][1] for f in frames])
            legal = np.zeros((len(frames), ACTIONS), np.bool_)
            teacher, human = np.full(len(frames), IGNORE, np.int64), np.full(len(frames), IGNORE, np.int64)
            for t, frame in enumerate(frames):
                if frame['color'] == color:
                    legal[t, list(frame['legal'].values())] = True
                    teacher[t], human[t] = frame['teacher'], frame['human']
                else:
                    legal[t, 4672] = True
            path = folder/f'sequence_{len(sequences):04d}.npz'
            np.savez_compressed(path, observations=obs, legal=legal, teacher=teacher,
                                human=human, board_targets=boards)
            sequences.append(dict(path=str(path), sha256=digest(path), game=game['id'],
                group=game['group'], color=color, split='validation' if game['group'] in heldout else 'train',
                labels=int((teacher != IGNORE).sum()), frames=len(frames)))
    for split in ('train', 'validation'):
        if not sum(s['labels'] for s in sequences if s['split'] == split):
            raise ValueError('Teacher cache needs labels in both game-level folds')
    manifest = dict(format=1, source=str(args.pgn.resolve()), source_sha256=digest(args.pgn),
        teacher_id=teacher_id, teacher_engine=str(args.engine.resolve()), teacher_network=str(args.network.resolve()),
        teacher_nodes=args.nodes, teacher_labels=labeled, teacher_failures=failures,
        teacher_seconds=time.monotonic()-begun, replay=stats, sequences=sequences,
        no_full_board_in_student_inputs=True, legal_action_count=ACTIONS,
        split='by match, with both colors and split chapters kept together')
    atomic_json(folder/'manifest.json', manifest)
    print(json.dumps({k:manifest[k] for k in ('teacher_labels','teacher_seconds','replay')}))


class Student(nn.Module):
    """Native bias-free encoder/decoder and four highway MinGRU layers."""
    def __init__(self, hidden=512, layers=4, reconstruction=False):
        super().__init__()
        self.hidden, self.layers = hidden, layers
        self.encoder = nn.Linear(OBS, hidden, bias=False)
        self.decoder = nn.Linear(hidden, ACTIONS+1, bias=False)
        self.projections = nn.ModuleList(nn.Linear(hidden, 3*hidden, bias=False) for _ in range(layers))
        self.reconstruction = nn.Linear(hidden, 448) if reconstruction else None

    def forward(self, observations, state=None):
        # Signature deliberately accepts no board truth, teacher logits or FEN.
        if state is None:
            state = observations.new_zeros(self.layers, observations.shape[1], self.hidden)
        # A layer's inputs are independent of its own recurrent state. Project
        # the whole sequence together, then carry that state in temporal order.
        # This preserves the native recurrence and BPTT while avoiding a tiny
        # encoder/projection matrix multiplication for every individual frame.
        features = self.encoder(observations)
        states = []
        for projection, hidden in zip(self.projections, state.unbind(0)):
            z, gate, highway = projection(features).chunk(3, -1)
            candidate = torch.where(z >= 0, z+.5, z.sigmoid())
            gate, highway = gate.sigmoid(), highway.sigmoid()
            history = []
            for g, value in zip(gate.unbind(0), candidate.unbind(0)):
                hidden = hidden+g*(value-hidden)
                history.append(hidden)
            features = highway*torch.stack(history)+(1-highway)*features
            states.append(hidden)
        logits = self.decoder(features)[..., :ACTIONS]
        reconstruction = None if self.reconstruction is None else self.reconstruction(features).reshape(*features.shape[:2], 64, 7)
        return logits, torch.stack(states), reconstruction

    def native_parameters(self):
        return [self.encoder.weight, self.decoder.weight]+[p.weight for p in self.projections]

    def load_native(self, path):
        data = np.fromfile(path, dtype='<f4')
        offset = 0
        with torch.no_grad():
            for parameter in self.native_parameters():
                offset = (offset+7)//8*8
                end = offset+parameter.numel()
                parameter.copy_(torch.from_numpy(data[offset:end].copy()).reshape(parameter.shape))
                offset = end
        if offset != data.size or not np.isfinite(data).all():
            raise ValueError('Wrong native policy size or nonfinite weights')
        if self.reconstruction is not None:
            raw = Path(str(path)+'.recon').read_bytes()
            if struct.unpack('<4I', raw[:16]) != (0x44435231, 1, self.hidden, 448):
                raise ValueError('Wrong reconstruction head header')
            head = np.frombuffer(raw[16:], '<f4').copy()
            if head.size != 448*self.hidden+448 or not np.isfinite(head).all():
                raise ValueError('Wrong reconstruction head size')
            with torch.no_grad():
                self.reconstruction.weight.copy_(torch.from_numpy(head[:448*self.hidden]).reshape(448, self.hidden))
                self.reconstruction.bias.copy_(torch.from_numpy(head[448*self.hidden:]))
        return self

    def save_native(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        pieces, size = [], 0
        for parameter in self.native_parameters():
            padding = (-size) % 8
            pieces.append(np.zeros(padding, np.float32))
            data = parameter.detach().cpu().numpy().reshape(-1).astype('<f4')
            if not np.isfinite(data).all():
                raise ValueError('Refusing to save nonfinite policy')
            pieces.append(data)
            size += padding+data.size
        temporary = Path(str(path)+'.tmp')
        np.concatenate(pieces).tofile(temporary)
        if self.reconstruction is not None:
            head = np.concatenate([self.reconstruction.weight.detach().cpu().numpy().reshape(-1),
                                   self.reconstruction.bias.detach().cpu().numpy()]).astype('<f4')
            if not np.isfinite(head).all():
                raise ValueError('Refusing to save nonfinite reconstruction head')
            Path(str(path)+'.recon').write_bytes(struct.pack('<4I', 0x44435231, 1, self.hidden, 448)+head.tobytes())
        temporary.replace(path)


def sequence_tensors(row):
    if digest(row['path']) != row['sha256']:
        raise ValueError('Dataset sequence changed')
    with np.load(row['path']) as data:
        return {k:torch.from_numpy(data[k].copy()).unsqueeze(1) for k in data.files}


def losses(logits, reconstruction, data, source='teacher'):
    if source == 'mixed':
        teacher, auxiliary, nt, masked = losses(logits, reconstruction, data, 'teacher')
        human, _, nh, _ = losses(logits, None, data, 'human')
        return .5*(teacher+human), auxiliary, max(nt,nh), masked
    target = data[source]
    valid = target != IGNORE
    if valid.any() and not data['legal'][valid].gather(1, target[valid].unsqueeze(1)).all():
        raise ValueError('Teacher target is outside the native legal-action mask')
    masked = logits.masked_fill(~data['legal'], -1e9)
    policy = F.cross_entropy(masked[valid], target[valid]) if valid.any() else logits.sum()*0
    auxiliary = logits.sum()*0
    if reconstruction is not None:
        board = data['board_targets']
        hidden = board != IGNORE
        if hidden.any():
            auxiliary = F.cross_entropy(reconstruction[hidden], board[hidden])
    return policy, auxiliary, int(valid.sum()), masked


def validation(model, rows, source, reference=None):
    total_loss, total_correct, count, recon_loss, recon_count = 0., 0, 0, 0., 0
    pieces, piece_correct, occupied_correct = 0, 0, 0
    sources = ('teacher','human') if source == 'mixed' else (source,)
    source_metrics = {key:dict(loss=0.,correct=0,count=0) for key in sources}
    kl_sum, kl_count = 0., 0
    with torch.no_grad():
        for row in rows:
            data = sequence_tensors(row)
            state = None
            reference_state = None
            for start in range(0, len(data['observations']), 32):
                batch = {k:v[start:start+32] for k,v in data.items()}
                logits, state, head = model(batch['observations'].float(), state)
                ce, aux, n, masked = losses(logits, head, batch, source)
                if reference is not None:
                    original, reference_state, _ = reference(batch['observations'].float(), reference_state)
                    acting = batch['human'] != IGNORE
                    original = original.masked_fill(~batch['legal'], -1e9)
                    kl_sum += float(F.kl_div(F.log_softmax(masked[acting],-1),
                        F.softmax(original[acting],-1),reduction='sum')) if acting.any() else 0
                    kl_count += int(acting.sum())
                total_loss += float(ce)*n
                count += n
                for key in sources:
                    valid = batch[key] != IGNORE
                    amount = int(valid.sum())
                    if amount:
                        source_metrics[key]['loss'] += float(F.cross_entropy(masked[valid],batch[key][valid]))*amount
                        source_metrics[key]['correct'] += int((masked.argmax(-1)[valid] == batch[key][valid]).sum())
                        source_metrics[key]['count'] += amount
                if head is not None:
                    hidden = batch['board_targets'] != IGNORE
                    truth = batch['board_targets'][hidden]
                    prediction = head.argmax(-1)[hidden]
                    hn = int(hidden.sum())
                    recon_loss += float(aux)*hn
                    recon_count += hn
                    pieces += int((truth>0).sum())
                    piece_correct += int(((truth>0)&(prediction==truth)).sum())
                    occupied_correct += int(((truth>0)==(prediction>0)).sum())
    result = dict(labels=count, reconstruction_ce=recon_loss/max(recon_count,1),
        hidden_piece_recall=piece_correct/max(pieces,1), occupancy_accuracy=occupied_correct/max(recon_count,1))
    for key, value in source_metrics.items():
        result[key+'_ce'] = value['loss']/max(value['count'],1)
        result[key+'_accuracy'] = value['correct']/max(value['count'],1)
    result['policy_ce'] = sum(result[k+'_ce'] for k in sources)/len(sources)
    result['move_accuracy'] = sum(result[k+'_accuracy'] for k in sources)/len(sources)
    result['reference_kl'] = kl_sum/max(kl_count,1)
    return result


def train(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    folder = args.output.resolve()
    if folder.exists():
        raise ValueError('Use a new output folder for an independent pretraining arm')
    folder.mkdir(parents=True)
    manifest = json.loads((args.dataset/'manifest.json').read_text())
    train_rows = [r for r in manifest['sequences'] if r['split'] == 'train']
    validation_rows = [r for r in manifest['sequences'] if r['split'] == 'validation']
    model = Student(reconstruction=args.reconstruction).load_native(args.weights)
    reference = copy.deepcopy(model).eval().requires_grad_(False)
    original_value = model.decoder.weight[-1].detach().clone()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    start_score = validation(model, validation_rows, args.targets, reference)
    best_score, best_update = start_score['policy_ce'], 0
    model.save_native(folder/'best.bin')
    protocol = dict(source_weights=str(args.weights.resolve()), source_sha256=digest(args.weights),
        dataset=str(args.dataset.resolve()), dataset_sha256=digest(args.dataset/'manifest.json'),
        teacher=manifest['teacher_id'], targets=args.targets, seed=args.seed, updates=args.updates,
        learning_rate=args.learning_rate, final_learning_rate=args.final_learning_rate,
        reconstruction_lambda=.1 if args.reconstruction else 0, horizon=args.horizon,
        anchor_coefficient=args.anchor_coefficient, maximum_reference_kl=args.max_kl,
        student_observation_size=OBS, full_board_inputs=False, optimizer='Adam', gradient_clip=1.5,
        initial_validation=start_score)
    atomic_json(folder/'protocol.json', protocol)
    begun, updates, events = time.monotonic(), 0, []
    rng = random.Random(args.seed)
    while updates < args.updates:
        rng.shuffle(train_rows)
        for row in train_rows:
            data = sequence_tensors(row)
            state = None
            reference_state = None
            for start in range(0, len(data['observations']), args.horizon):
                batch = {k:v[start:start+args.horizon] for k,v in data.items()}
                initial_state = state
                logits, state, head = model(batch['observations'].float(), state)
                with torch.no_grad():
                    original, reference_state, _ = reference(batch['observations'].float(), reference_state)
                ce, aux, n, _ = losses(logits, head, batch, args.targets)
                state = state.detach()
                if n == 0:
                    continue
                if time.monotonic()-begun > args.seconds:
                    raise TimeoutError('Offline pilot wall-time cap reached; best checkpoint is retained')
                fraction = updates/max(args.updates-1, 1)
                lr = args.final_learning_rate+.5*(args.learning_rate-args.final_learning_rate)*(1+math.cos(math.pi*fraction))
                for group in optimizer.param_groups:
                    group['lr'] = lr
                acting = batch['human'] != IGNORE
                original = original.masked_fill(~batch['legal'], -1e9)
                reference_probs = F.softmax(original[acting],-1)
                current = logits.masked_fill(~batch['legal'], -1e9)
                anchor = F.kl_div(F.log_softmax(current[acting],-1),reference_probs,reduction='batchmean')
                objective = ce+protocol['reconstruction_lambda']*aux+args.anchor_coefficient*anchor
                optimizer.zero_grad()
                objective.backward()
                norm = nn.utils.clip_grad_norm_(model.parameters(), 1.5, error_if_nonfinite=True)
                before = {k:v.detach().clone() for k,v in model.state_dict().items()}
                optimizer_before = copy.deepcopy(optimizer.state_dict())
                accepted, measured_kl = False, 0.
                for attempt in range(8):
                    if attempt:
                        model.load_state_dict(before)
                        optimizer.load_state_dict(optimizer_before)
                    for group in optimizer.param_groups:
                        group['lr'] = lr/(2**attempt)
                    optimizer.step()
                    with torch.no_grad():
                        proposed, _, _ = model(batch['observations'].float(), initial_state)
                        proposed = proposed.masked_fill(~batch['legal'], -1e9)
                        measured_kl = float(F.kl_div(F.log_softmax(proposed[acting],-1),reference_probs,reduction='batchmean'))
                    if not args.max_kl or measured_kl <= args.max_kl:
                        accepted = True
                        break
                if not accepted:
                    model.load_state_dict(before)
                    optimizer.load_state_dict(optimizer_before)
                updates += 1
                events.append(dict(update=updates, learning_rate=lr, policy_ce=float(ce.detach()),
                    effective_learning_rate=lr/(2**attempt), accepted=accepted, reference_kl=measured_kl,
                    reconstruction_ce=float(aux.detach()), labels=n, gradient_norm=float(norm)))
                if updates % 8 == 0 or updates == args.updates:
                    score = validation(model, validation_rows, args.targets, reference)
                    events[-1]['validation'] = score
                    if score['policy_ce'] < best_score and (not args.max_kl or score['reference_kl'] <= args.max_kl):
                        best_score, best_update = score['policy_ce'], updates
                        model.save_native(folder/'best.bin')
                    atomic_json(folder/'progress.json', dict(updates=updates, best_update=best_update,
                        elapsed_seconds=time.monotonic()-begun, events=events))
                if updates >= args.updates:
                    break
            if updates >= args.updates:
                break
        if not any(r['labels'] for r in train_rows):
            raise ValueError('No teacher labels in the training fold')
    if not torch.equal(model.decoder.weight[-1].detach(), original_value):
        raise ValueError('Imitation unexpectedly changed the value decoder row')
    model.save_native(folder/'final.bin')
    atomic_json(folder/'result.json', dict(updates=updates, elapsed_seconds=time.monotonic()-begun,
        initial_validation=start_score, final_validation=validation(model, validation_rows, args.targets, reference),
        best_validation_ce=best_score, best_update=best_update, weights=str(folder/'best.bin'),
        sha256=digest(folder/'best.bin'), reconstruction_lambda=protocol['reconstruction_lambda']))
    print((folder/'result.json').read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('--pgn', type=Path, required=True)
    prep.add_argument('--folder', type=Path, required=True)
    prep.add_argument('--engine', type=Path, required=True)
    prep.add_argument('--network', type=Path, required=True)
    prep.add_argument('--nodes', type=int, default=1)
    prep.add_argument('--backend', default='eigen')
    prep.add_argument('--max-labels', type=int, default=1024)
    prep.add_argument('--seconds', type=float, default=180)
    prep.add_argument('--seed', type=int, default=73)
    trainer = sub.add_parser('train')
    trainer.add_argument('--dataset', type=Path, required=True)
    trainer.add_argument('--weights', type=Path, required=True)
    trainer.add_argument('--output', type=Path, required=True)
    trainer.add_argument('--reconstruction', action='store_true')
    trainer.add_argument('--targets', choices=['teacher','human','mixed'], default='mixed')
    trainer.add_argument('--learning-rate', type=float, default=.0006)
    trainer.add_argument('--final-learning-rate', type=float, default=.0001)
    trainer.add_argument('--updates', type=int, default=32)
    trainer.add_argument('--horizon', type=int, default=32)
    trainer.add_argument('--seconds', type=float, default=180)
    trainer.add_argument('--threads', type=int, default=2)
    trainer.add_argument('--seed', type=int, default=73)
    trainer.add_argument('--anchor-coefficient', type=float, default=0)
    trainer.add_argument('--max-kl', type=float, default=0)
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args)
    else:
        train(args)


if __name__ == '__main__':
    main()
