#!/usr/bin/env python3
"""Rated human-only fog imitation and cached Lc0 labels, with GPU sequence training."""
import argparse
import copy
import json
import math
import os
from pathlib import Path
import random
import re
import time

import chess
import chess.engine
import numpy as np
import torch
from torch.nn import functional as F

from pretrain_darkchess import Native, Student, OBS, ACTIONS, IGNORE, losses, digest
from evaluate_darkchess_paragons import atomic_json


def resolve_move(board, token, native_moves):
    """Resolve SAN against native moves, including king captures and pinned pieces."""
    san = re.sub(r'[+#!?]+$', '', re.sub(r'\s+', '', token)).replace('0', 'O')
    if re.fullmatch('[a-h][1-8][a-h][1-8][qrbn]?', san):
        if san in native_moves:
            return chess.Move.from_uci(san)
        raise ValueError('UCI move outside native moves: '+san)
    if san in ('O-O', 'O-O-O'):
        rank = '1' if board.turn else '8'
        uci = 'e'+rank+('g' if san == 'O-O' else 'c')+rank
        if uci in native_moves:
            return chess.Move.from_uci(uci)
        raise ValueError('Invalid castling: '+san)
    match = re.fullmatch(r'([KQRBN])?([a-h])?([1-8])?x?([a-h][1-8])(?:=([QRBN]))?', san)
    if not match:
        raise ValueError('Unsupported fog SAN: '+san)
    piece, file, rank, destination, promotion = match.groups()
    kind = chess.PIECE_SYMBOLS.index((piece or 'P').lower())
    candidates = []
    for uci in native_moves:
        move = chess.Move.from_uci(uci)
        if board.piece_type_at(move.from_square) != kind or chess.square_name(move.to_square) != destination:
            continue
        origin = chess.square_name(move.from_square)
        if file and origin[0] != file or rank and origin[1] != rank:
            continue
        if move.promotion != (chess.PIECE_SYMBOLS.index(promotion.lower()) if promotion else None):
            continue
        candidates.append(move)
    if len(candidates) > 1:
        # Chess.com's SAN may omit a pinned alternative because standard SAN
        # disambiguates using check-legal moves. Never guess a residual tie.
        legal = [m for m in candidates if board.is_legal(m)]
        if len(legal) == 1:
            return legal[0]
    if len(candidates) != 1:
        raise ValueError('Ambiguous/unavailable native SAN: '+san)
    return candidates[0]


def prepare(args):
    folder = args.folder.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    if (folder/'manifest.json').exists():
        raise ValueError('Use a new dataset directory')
    corpus = json.loads(args.corpus.read_text())
    expert_path=getattr(args,'expert_players',None)
    experts={name.casefold() for name in json.loads(expert_path.read_text())} if expert_path else set()
    def is_expert(name,ratings):
        return name.casefold() in experts or ratings.get(name,0)>=args.minimum_rating
    games, seen = [], set()
    for game in corpus['games']:
        if game.get('variant') != 'Fog of War' or not isinstance(game.get('moves'), list):
            continue
        key = str(game['gameId'])
        if key in seen:
            continue
        seen.add(key)
        ratings = {p['username']:p.get('rating') or 0 for p in game['players']}
        if any(is_expert(name,ratings) for name in ratings):
            games.append(game)
    rng = random.Random(args.seed)
    rng.shuffle(games)
    heldout = {str(g['gameId']) for g in games[:max(1, round(.2*len(games)))]}
    native = Native()
    engine = chess.engine.SimpleEngine.popen_uci([str(args.engine.resolve()),
        '--weights='+str(args.network.resolve()), '--backend=eigen', '--threads=1',
        '--minibatch-size=1', '--max-prefetch=0', '--nncache=1000'], timeout=30)
    teacher_id = digest(args.engine)+':'+digest(args.network)+':nodes='+str(args.nodes)
    cache_path = folder/'teacher_cache.jsonl'
    cache = {r['key']:r for r in map(json.loads,cache_path.read_text().splitlines())} if cache_path.exists() else {}
    stats = dict(selected_games=len(games), games_saved=0, plies=0, human_labels=0,
        teacher_labels=0, native_terminal_truncations=0, excluded_native_losing_moves=0,
        unsupported_moves=0, recorded_terminations=0, teacher_failures=0)
    sequences, began = [], time.monotonic()
    try:
        for index, record in enumerate(games):
            game, board = native.lib.offline_new(), chess.Board()
            ratings = {p['username']:p.get('rating') or 0 for p in record['players']}
            human_colors = [c for c,name in ((1,record['white']),(-1,record['black'])) if is_expert(name,ratings)]
            colors = [1,-1] if getattr(args,'label_both_colors',False) else human_colors
            frames = []
            try:
                tokens=[re.sub(r'\s+','',token) for token in record['moves']]
                # Only trailing result glyphs can be stripped without losing
                # a real move and shifting every subsequent observation.
                while tokens and not re.search(r'[a-h][1-8]|^[O0]-[O0]',tokens[-1]):
                    tokens.pop();stats['recorded_terminations']+=1
                for token_index,token in enumerate(tokens):
                    if native.lib.offline_done(game):
                        stats['native_terminal_truncations'] += 1
                        break
                    legal = native.moves(game)
                    try:
                        move = resolve_move(board,token,legal)
                    except ValueError:
                        stats['unsupported_moves'] += 1
                        break
                    color = native.lib.offline_turn(game)
                    frame = dict(color=color, observations={c:native.observe(game,c) for c in colors},
                        legal=list(legal.values()),human=legal[move.uci()],teacher=IGNORE)
                    # Advance native truth before accepting a target, so moves
                    # that immediately lose under our rules are never imitated.
                    native.lib.offline_step(game,legal[move.uci()])
                    if native.lib.offline_done(game) and native.lib.offline_winner(game)==-color:
                        stats['excluded_native_losing_moves'] += 1
                        break
                    if color in colors and board.is_valid():
                        valid = [chess.Move.from_uci(u) for u in legal if chess.Move.from_uci(u) in board.legal_moves]
                        if valid:
                            import hashlib
                            history = ' '.join(m.uci() for m in board.move_stack)
                            key = hashlib.sha256((teacher_id+':'+history+':'+board.fen()).encode()).hexdigest()
                            if key not in cache:
                                result = engine.play(board,chess.engine.Limit(nodes=args.nodes),root_moves=valid)
                                if result.move and result.move.uci() in legal:
                                    cache[key] = dict(key=key,fen=board.fen(),history=history,move=result.move.uci())
                                    with cache_path.open('a') as stream:
                                        stream.write(json.dumps(cache[key])+'\n')
                                else:
                                    stats['teacher_failures'] += 1
                            if key in cache:
                                frame['teacher'] = legal[cache[key]['move']]
                    frames.append(frame)
                    board.push(move)
                for color in colors:
                    if len(frames)<4:
                        continue
                    n=len(frames)
                    legal=np.zeros((n,ACTIONS),np.bool_)
                    human=np.full(n,IGNORE,np.int64);teacher=human.copy()
                    for t,f in enumerate(frames):
                        if f['color']==color:
                            legal[t,f['legal']]=True
                            if color in human_colors:human[t]=f['human']
                            teacher[t]=f['teacher']
                        else:
                            legal[t,4672]=True
                    if not (teacher!=IGNORE).any():
                        continue
                    path=folder/f'sequence_{len(sequences):05d}.npz'
                    np.savez_compressed(path,observations=np.stack([f['observations'][color][0] for f in frames]),
                        board_targets=np.stack([f['observations'][color][1] for f in frames]),
                        legal=legal,human=human,teacher=teacher)
                    name=record['white'] if color==1 else record['black']
                    sequences.append(dict(path=str(path),sha256=digest(path),game=str(record['gameId']),
                        player=name,rating=ratings[name],color=color,frames=n,labels=int((teacher!=IGNORE).sum()),
                        human_labels=int((human!=IGNORE).sum()),split='validation' if str(record['gameId']) in heldout else 'train'))
                    stats['human_labels']+=int((human!=IGNORE).sum());stats['teacher_labels']+=int((teacher!=IGNORE).sum())
                if frames:stats['games_saved']+=1;stats['plies']+=len(frames)
            finally:
                native.lib.offline_free(game)
            if index%10==0:
                atomic_json(folder/'progress.json',dict(games_processed=index+1,elapsed_seconds=time.monotonic()-began,**stats))
    finally:
        engine.quit()
    manifest=dict(format=2,source=str(args.corpus.resolve()),source_sha256=digest(args.corpus),
        teacher_id=teacher_id,teacher_nodes=args.nodes,minimum_human_rating=args.minimum_rating,
        sequences=sequences,statistics=stats,elapsed_seconds=time.monotonic()-began,
        student_inputs='native fog observations only',expert_players=sorted(experts),
        label_both_colors=getattr(args,'label_both_colors',False),
        human_labels='only documented top-player usernames or seats at or above minimum fog rating',
        split='whole game ID; both seats kept together')
    if not all(any(s['split']==split for s in sequences) for split in ('train','validation')):
        raise ValueError('Missing training or held-out games')
    atomic_json(folder/'manifest.json',manifest)
    print(json.dumps({k:v for k,v in manifest.items() if k!='sequences'}),flush=True)


def load_sequences(rows):
    result=[]
    for row in rows:
        if digest(row['path'])!=row['sha256']:raise ValueError('Dataset changed')
        with np.load(row['path']) as data:
            result.append({k:torch.from_numpy(data[k].copy()) for k in data.files})
    return result


def padded_batch(sequences,device):
    n=max(len(s['observations']) for s in sequences); b=len(sequences)
    data=dict(observations=torch.zeros(n,b,OBS),legal=torch.zeros(n,b,ACTIONS,dtype=torch.bool),
        human=torch.full((n,b),IGNORE,dtype=torch.long),teacher=torch.full((n,b),IGNORE,dtype=torch.long),
        board_targets=torch.full((n,b,64),IGNORE,dtype=torch.long))
    data['legal'][:,:,4672]=True
    for i,seq in enumerate(sequences):
        for key,value in seq.items():data[key][:len(value),i]=value
    return {k:v.to(device) for k,v in data.items()}


@torch.no_grad()
def evaluate(model,sequences,batch_size,device):
    # Accumulate on-device; converting every count/loss to a Python number
    # would synchronize the GPU dozens of times per recurrent chunk.
    names=('human_ce','teacher_ce','human_correct','teacher_correct','human_n','teacher_n',
           'reconstruction_ce','hidden_n','pieces','piece_correct','occupancy_correct','invalid')
    totals=torch.zeros(len(names),dtype=torch.float64,device=device)
    sums=dict(zip(names,totals.unbind()))
    for index in range(0,len(sequences),batch_size):
        data=padded_batch(sequences[index:index+batch_size],device);state=None
        for start in range(0,len(data['observations']),32):
            batch={k:v[start:start+32] for k,v in data.items()}
            logits,state,head=model(batch['observations'],state)
            masked=logits.masked_fill(~batch['legal'],-1e9)
            predicted_action=masked.argmax(-1)
            for key in ('human','teacher'):
                target=batch[key];valid=target!=IGNORE
                legal=batch['legal'].gather(-1,target.clamp_min(0).unsqueeze(-1)).squeeze(-1)
                sums['invalid'].add_((valid&~legal).sum())
                sums[key+'_ce'].add_(F.cross_entropy(masked.flatten(0,1),target.flatten(),
                                                   ignore_index=IGNORE,reduction='sum'))
                sums[key+'_correct'].add_(((predicted_action==target)&valid).sum())
                sums[key+'_n'].add_(valid.sum())
            hidden=batch['board_targets']!=IGNORE;truth=batch['board_targets'][hidden]
            predicted=head.argmax(-1)[hidden]
            sums['reconstruction_ce'].add_(F.cross_entropy(head.reshape(-1,7),batch['board_targets'].reshape(-1),
                                                          ignore_index=IGNORE,reduction='sum'))
            sums['hidden_n'].add_(hidden.sum())
            sums['pieces'].add_((truth>0).sum());sums['piece_correct'].add_(((truth>0)&(predicted==truth)).sum())
            occupied=(1-head.softmax(-1)[...,0])[hidden]>=.5
            sums['occupancy_correct'].add_((occupied==(truth>0)).sum())
    sums=dict(zip(names,totals.cpu().tolist()))
    if sums['invalid']:raise ValueError('Teacher target is outside the native legal-action mask')
    result={key+'_ce':sums[key+'_ce']/max(sums[key+'_n'],1) for key in ('human','teacher')}
    result.update({key+'_accuracy':sums[key+'_correct']/max(sums[key+'_n'],1) for key in ('human','teacher')})
    result.update(policy_ce=.5*(result['human_ce']+result['teacher_ce']),
        reconstruction_ce=sums['reconstruction_ce']/max(sums['hidden_n'],1),
        hidden_piece_recall=sums['piece_correct']/max(sums['pieces'],1),
        occupancy_accuracy=sums['occupancy_correct']/max(sums['hidden_n'],1))
    return result


def train(args):
    torch.set_num_threads(2);torch.manual_seed(args.seed)
    if args.batch_size<1 or args.updates<1 or args.seconds<1 or args.validate_every<1 or args.patience<1:
        raise ValueError('Training budgets, batching and validation cadence must be positive')
    device=torch.device(args.device)
    if device.type=='cuda':
        if not torch.cuda.is_available():raise RuntimeError('CUDA device required')
        torch.cuda.set_per_process_memory_fraction(.20)
    folder=args.folder.resolve();folder.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((args.dataset/'manifest.json').read_text())
    rows={split:[r for r in manifest['sequences'] if r['split']==split] for split in ('train','validation')}
    sequences={split:load_sequences(rows[split]) for split in rows}
    model=Student(reconstruction=True).load_native(args.weights).to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=args.learning_rate)
    original_value=model.decoder.weight[-1].detach().clone()
    resume=folder/'resume.pt';updates,epoch,best_update,stale,elapsed=0,0,0,0,0.
    best=math.inf
    if resume.exists():
        saved=torch.load(resume,map_location=device,weights_only=False)
        model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer'])
        updates,epoch,best_update,stale,elapsed,best=[saved[k] for k in ('updates','epoch','best_update','stale','elapsed','best')]
    protocol=dict(source_weights=str(args.weights.resolve()),source_sha256=digest(args.weights),
        dataset_sha256=digest(args.dataset/'manifest.json'),device=str(device),batch_size=args.batch_size,
        horizon=32,lambda_reconstruction=.1,human_weight=.5,lc0_weight=.5,learning_rate=args.learning_rate,
        final_learning_rate=args.final_learning_rate,max_updates=args.updates,max_seconds=args.seconds,
        patience_checks=args.patience,validation_every=args.validate_every,seed=args.seed)
    if (folder/'protocol.json').exists() and json.loads((folder/'protocol.json').read_text())!=protocol:
        raise ValueError('Pretraining protocol changed')
    atomic_json(folder/'protocol.json',protocol)
    began=time.monotonic();rng=random.Random(args.seed+epoch)
    def save_state(score,reason='training'):
        nonlocal best,best_update,stale
        if score['policy_ce']<best-.001:
            best,best_update,stale=score['policy_ce'],updates,0
            model.save_native(folder/'best.bin')
        else:stale+=1
        payload=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),updates=updates,epoch=epoch,
            best_update=best_update,stale=stale,elapsed=elapsed+time.monotonic()-began,best=best)
        torch.save(payload,folder/'resume.tmp');(folder/'resume.tmp').replace(resume)
        atomic_json(folder/'progress.json',dict(status=reason,updates=updates,epoch=epoch,best_update=best_update,
            best_validation_ce=best,validation=score,elapsed_seconds=payload['elapsed'],stale_checks=stale,
            gpu_memory_bytes=torch.cuda.max_memory_allocated() if device.type=='cuda' else 0))
        print(json.dumps(dict(updates=updates,epoch=epoch,validation=score,elapsed=payload['elapsed'])),flush=True)
    if not resume.exists():save_state(evaluate(model,sequences['validation'],args.batch_size,device))
    reason='update_limit'
    done=False
    while updates<args.updates and not done:
        epoch+=1;order=list(sequences['train']);rng.shuffle(order)
        for index in range(0,len(order),args.batch_size):
            data=padded_batch(order[index:index+args.batch_size],device);state=None
            for start in range(0,len(data['observations']),32):
                if elapsed+time.monotonic()-began>=args.seconds:reason='time_limit';done=True;break
                batch={k:v[start:start+32] for k,v in data.items()}
                logits,state,head=model(batch['observations'],state);state=state.detach()
                ce,aux,n,_=losses(logits,head,batch,'mixed')
                # Keep both sources present in every optimizer update, including
                # at the padded tails of games with different lengths.
                if not n or not (batch['human']!=IGNORE).any() or not (batch['teacher']!=IGNORE).any():continue
                fraction=min(1.,updates/max(args.updates-1,1))
                lr=args.final_learning_rate+.5*(args.learning_rate-args.final_learning_rate)*(1+math.cos(math.pi*fraction))
                for group in optimizer.param_groups:group['lr']=lr
                optimizer.zero_grad(set_to_none=True);(ce+.1*aux).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.5,error_if_nonfinite=True);optimizer.step()
                updates+=1
                if updates%args.validate_every==0:
                    save_state(evaluate(model,sequences['validation'],args.batch_size,device))
                    if stale>=args.patience:reason='validation_plateau';done=True;break
                if updates>=args.updates:done=True;break
            if done:break
    if not torch.equal(original_value,model.decoder.weight[-1]):raise ValueError('Value head changed during imitation')
    score=evaluate(model,sequences['validation'],args.batch_size,device);save_state(score,reason)
    model.save_native(folder/'final.bin')
    atomic_json(folder/'result.json',dict(status='complete',stop_reason=reason,updates=updates,epochs=epoch,
        elapsed_seconds=elapsed+time.monotonic()-began,best_update=best_update,best_validation_ce=best,
        weights=str(folder/'best.bin'),sha256=digest(folder/'best.bin'),validation=score))


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('prepare');q.add_argument('--corpus',type=Path,required=True);q.add_argument('--folder',type=Path,required=True)
    q.add_argument('--engine',type=Path,required=True);q.add_argument('--network',type=Path,required=True)
    q.add_argument('--minimum-rating',type=int,default=2200);q.add_argument('--nodes',type=int,default=1);q.add_argument('--seed',type=int,default=73)
    q.add_argument('--expert-players',type=Path);q.add_argument('--label-both-colors',action='store_true')
    q=sub.add_parser('train');q.add_argument('--dataset',type=Path,required=True);q.add_argument('--folder',type=Path,required=True)
    q.add_argument('--weights',type=Path,required=True);q.add_argument('--device',default='cuda');q.add_argument('--batch-size',type=int,default=16)
    q.add_argument('--updates',type=int,default=5000);q.add_argument('--seconds',type=int,default=21600)
    q.add_argument('--learning-rate',type=float,default=.0006);q.add_argument('--final-learning-rate',type=float,default=.0001)
    q.add_argument('--validate-every',type=int,default=100);q.add_argument('--patience',type=int,default=12);q.add_argument('--seed',type=int,default=73)
    args=p.parse_args();prepare(args) if args.command=='prepare' else train(args)


if __name__=='__main__':main()
