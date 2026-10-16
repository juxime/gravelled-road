#!/usr/bin/env python3
"""Single-pass fresh Lc0 imitation with recurrent board loss and an expert guard.

Full boards belong only to the teacher and supervised targets. The student sees
the native fog observation sequence, including unsupervised opening burn-in.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import chess
import chess.engine
import numpy as np
import torch

from pretrain_darkchess import Native, Student, ACTIONS, IGNORE, losses, digest
from pretrain_darkchess_expert import load_sequences, padded_batch, evaluate
from evaluate_darkchess_paragons import atomic_json


def context_key(history, fen):
    # Include the full observed history, not just FEN: this is a recurrent agent.
    return hashlib.sha256((history+':'+fen).encode()).hexdigest()


class Ledger:
    """Durable exclusion of old data and previously generated contexts.

    Reserve before optimization. A preemption can discard an unfinished batch,
    but cannot cause a previously supervised context to be replayed on resume.
    """
    def __init__(self, path, previous_cache):
        with previous_cache.open() as stream:
            self.seen={context_key(r['history'],r['fen']):'previous' for r in map(json.loads,stream)}
        # An append-only ledger is small enough for memory and avoids any runtime
        # database dependency on the compute nodes. Repair an interrupted last line.
        path=Path(path)
        if path.exists():
            with path.open('rb+') as stream:
                while True:
                    offset=stream.tell();line=stream.readline()
                    if not line:break
                    if not line.endswith(b'\n'):
                        stream.seek(offset);stream.truncate();break
                    key,split=json.loads(line);self.seen[key]=split
        self.stream=path.open('a')

    def reserve(self, key, split):
        inserted=key not in self.seen
        if inserted:
            self.seen[key]=split;self.stream.write(json.dumps([key,split])+'\n')
        # Validation can be regenerated after an interrupted initial preparation.
        # Its per-game owner still excludes overlaps between validation games.
        if not inserted and split.startswith('validation:'):
            return self.seen[key]==split
        return inserted

    def commit(self):
        self.stream.flush();os.fsync(self.stream.fileno())

    def close(self):
        self.commit();self.stream.close()


def expert_bad(reference, score, accuracy_drop=.02, ce_increase=.10):
    return (score['human_accuracy'] < reference['human_accuracy']-accuracy_drop
            or score['human_ce'] > reference['human_ce']*(1+ce_increase))


def teacher_command(args):
    if getattr(args,'teacher','lc0')=='stockfish':
        return [str(args.engine.resolve())]
    executable=getattr(args,'accelerated_engine',None) or args.engine
    backend=getattr(args,'teacher_backend','eigen')
    command=[str(executable.resolve()),'policyhead','--weights='+str(args.network.resolve()),
        '--backend='+backend,'--nncache=0']
    if backend.startswith('cuda'):
        # UCI requests one position. Avoid allocating the default 1,024-position
        # buffers or padding each request to four redundant network evaluations.
        command.append('--backend-opts=max_batch=1,min_batch=1')
    return command


def generate_game(native, engine, ledger, seed, index, split, max_plies=192, limit=None):
    """Generate a complete prefix from reset; never train arbitrary FEN starts.

    Exploration changes the executed move, not the Lc0 target. Both perspectives
    retain every observation, but duplicate contexts have no losses at all.
    """
    rng = random.Random(f'{seed}:{split}:{index}')
    game, board = native.lib.offline_new(), chess.Board()
    frames, keys, fresh, queries = [], [], 0, 0
    identity = (split, index)
    try:
        for ply in range(max_plies):
            if native.lib.offline_done(game) or board.is_game_over():
                break
            moves = native.moves(game)
            valid = [m for m in board.legal_moves if m.uci() in moves]
            if not valid:
                break
            # Even duplicate burn-in positions must produce a coherent rollout.
            prediction = engine.play(board, limit or chess.engine.Limit(nodes=1), game=identity).move
            queries += 1
            if prediction not in valid:
                raise ValueError('Lc0 suggested a move incompatible with native rules')
            history = ' '.join(m.uci() for m in board.move_stack)
            key = context_key(history, board.fen())
            new = ledger.reserve(key, f'validation:{index}' if split=='validation' else split)
            fresh += int(new)
            frames.append(dict(color=native.lib.offline_turn(game),
                observations={c:native.observe(game,c) for c in (1,-1)},
                legal=list(moves.values()),teacher=moves[prediction.uci()],fresh=new))
            keys.append(key)
            # More opening variety, followed by mostly teacher continuations.
            move = rng.choice(valid) if rng.random() < (.35 if ply < 16 else .15) else prediction
            color = native.lib.offline_turn(game)
            native.lib.offline_step(game, moves[move.uci()])
            if native.lib.offline_done(game) and native.lib.offline_winner(game) == -color:
                raise ValueError('Standard-legal generated move lost immediately under native rules')
            board.push(move)
    finally:
        native.lib.offline_free(game)
    ledger.commit()
    if not frames:
        return [], dict(fresh=0,queries=queries,plies=0,keys=keys)
    sequences=[]
    for color in (1,-1):
        n=len(frames)
        legal=np.zeros((n,ACTIONS),np.bool_)
        target=np.full(n,IGNORE,np.int64)
        board_targets=np.full((n,64),IGNORE,np.int64)
        for t,f in enumerate(frames):
            if f['color']==color:
                legal[t,f['legal']]=True
                if f['fresh']:target[t]=f['teacher']
            else:legal[t,4672]=True
            if f['fresh']:board_targets[t]=f['observations'][color][1]
        sequences.append(dict(observations=torch.from_numpy(np.stack([f['observations'][color][0] for f in frames])),
            board_targets=torch.from_numpy(board_targets),legal=torch.from_numpy(legal),
            teacher=torch.from_numpy(target),human=torch.full((n,),IGNORE,dtype=torch.long)))
    return sequences,dict(fresh=fresh,queries=queries,plies=len(frames),keys=keys)


def score(model, sequences, batch_size, device):
    # Each game's memory remains independent. Grouping similar lengths reduces
    # padded RNN steps without subsampling any labels from the expert check.
    ordered=sorted(sequences,key=lambda s:len(s['observations']))
    result=evaluate(model,ordered,batch_size,device)
    for source in ('human','teacher'):
        result[source+'_n']=sum(int((s[source]!=IGNORE).sum()) for s in sequences)
    # This phase trains Lc0 only. Human CE is an independent stopping criterion.
    result['policy_ce']=result['teacher_ce']
    return result


def teacher_update(model, optimizer, batch, state, coefficient):
    if (batch['human']!=IGNORE).any():
        raise ValueError('Human expert examples are evaluation-only in this phase')
    logits,state,head=model(batch['observations'],state)
    ce,aux,n,_=losses(logits,head,batch,'teacher')
    if n:
        optimizer.zero_grad(set_to_none=True)
        (ce+coefficient*aux).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.5,error_if_nonfinite=True)
        optimizer.step()
    return state.detach(),n,float(ce.detach()),float(aux.detach())


def train(args):
    torch.set_num_threads(1);torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision(getattr(args,'matmul_precision','highest'))
    device=torch.device(args.device)
    if device.type=='cuda':torch.cuda.set_per_process_memory_fraction(.20)
    folder=args.folder.resolve();folder.mkdir(parents=True,exist_ok=True)
    teacher=getattr(args,'teacher','lc0')
    continue_until_target=getattr(args,'continue_until_target',False)
    teacher_name='Stockfish 8 depth '+str(getattr(args,'teacher_depth',2)) if teacher=='stockfish' else 'Lc0'
    protocol=dict(source_weights=str(args.weights.resolve()),source_sha256=digest(args.weights),
        source_head_sha256=digest(Path(str(args.weights)+'.recon')),
        expert_manifest_sha256=digest(args.experts/'manifest.json'),
        previous_cache_sha256=digest(args.previous_cache),engine_sha256=digest(args.engine),
        network_sha256=digest(args.network) if args.network else None,teacher='Lc0 policyhead; one network evaluation; full history',
        inputs='native fog observations only',human_weight=0,lc0_weight=1,
        lambda_reconstruction=args.reconstruction_lambda,learning_rate=args.learning_rate,
        final_learning_rate=args.final_learning_rate,max_seconds=args.seconds,seed=args.seed,
        batch_games=args.batch_games,max_plies=args.max_plies,horizon=32,
        validation_games=args.validation_games,validate_labels=args.validate_labels,
        expert_accuracy_drop=args.expert_accuracy_drop,expert_ce_increase=args.expert_ce_increase,
        expert_patience=args.expert_patience,target_accuracy=args.target_accuracy,
        replay='none; full-history duplicate contexts masked including reconstruction',
        exploration=dict(first_16_plies=.35,later=.15))
    if teacher=='stockfish':
        protocol.update(teacher='Stockfish; full-information shallow search; full history',lc0_weight=0,stockfish_weight=1,
            teacher_depth=args.teacher_depth,teacher_nodes=args.teacher_nodes,teacher_skill=20)
    if continue_until_target:
        protocol['continue_until_target']=True
    protocol_path=folder/'protocol.json'
    if protocol_path.exists() and json.loads(protocol_path.read_text())!=protocol:
        raise ValueError('Fresh-data pretraining protocol changed')
    atomic_json(protocol_path,protocol)
    ledger=Ledger(folder/'contexts.jsonl',args.previous_cache)
    native=Native()
    environment=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    command=teacher_command(args)
    engine=chess.engine.SimpleEngine.popen_uci(command,env=environment,timeout=30)
    teacher_limit=None
    if teacher=='stockfish':
        engine.configure({'Threads':1,'Hash':1,'Skill Level':20,'Minimum Thinking Time':0})
        teacher_limit=chess.engine.Limit(depth=args.teacher_depth,nodes=args.teacher_nodes)
    # The semantic protocol and guard baseline stay fixed across an execution
    # upgrade. Record the actual backend/binary separately for reproducibility.
    execution=dict(at=time.time(),engine=command[0],engine_sha256=digest(Path(command[0])),
        teacher_backend='stockfish-cpu' if teacher=='stockfish' else getattr(args,'teacher_backend','eigen'),
        matmul_precision=getattr(args,'matmul_precision','highest'),
        recurrent_execution='batched_projections_sequential_state_fp32',
        checkpoint_cadence='every_validation_check_and_exit',
        evaluation_batch_size=getattr(args,'evaluation_batch_size',None) or args.batch_games*2)
    with (folder/'execution.jsonl').open('a') as stream:stream.write(json.dumps(execution)+'\n')
    manifest=json.loads((args.experts/'manifest.json').read_text())
    # Only previously held-out expert games, and only the strong players' seats.
    expert_rows=[r for r in manifest['sequences'] if r['split']=='validation' and r['human_labels']>0]
    experts=load_sequences(expert_rows)
    if not experts or not sum(int((s['human']!=IGNORE).sum()) for s in experts):
        raise ValueError('No held-out expert labels for the stopping guard')
    model=Student(reconstruction=True).load_native(args.weights).to(device)
    original_value=model.decoder.weight[-1].detach().clone()
    optimizer=torch.optim.Adam(model.parameters(),lr=args.learning_rate)
    resume=folder/'resume.pt'
    state=dict(updates=0,next_game=0,fresh_labels=0,teacher_queries=0,games=0,elapsed=0.,
        best=math.inf,best_update=0,bad_checks=0,last_check_labels=0,rolling=[],last_ce=None,last_aux=None)
    if resume.exists():
        saved=torch.load(resume,map_location=device,weights_only=False)
        model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer']);state=saved['state']
    state.setdefault('phase_seconds',{key:0. for key in ('generation','fresh_evaluation','training','validation','checkpoint')})
    if sum(state['phase_seconds'].values())>state['elapsed']+1:
        # Ignore diagnostics produced by an older timing implementation. Model,
        # optimizer, supervised-context counts and the actual time budget survive.
        state['phase_seconds']={key:0. for key in state['phase_seconds']}
    began=time.monotonic()
    elapsed=lambda:state['elapsed']+time.monotonic()-began
    within_budget=lambda:continue_until_target or elapsed()<args.seconds
    def progress(status='training', validation=None, expert=None):
        payload=dict(status=status,updates=state['updates'],games_processed=state['games'],
            fresh_teacher_labels=state['fresh_labels'],teacher_queries=state['teacher_queries'],
            best_validation_ce=None if math.isinf(state['best']) else state['best'],
            best_update=state['best_update'],elapsed_seconds=elapsed(),
            reconstruction_lambda=args.reconstruction_lambda,train_teacher_ce=state['last_ce'],
            train_reconstruction_ce=state['last_aux'],expert_bad_checks=state['bad_checks'],
            teacher_backend=execution['teacher_backend'],matmul_precision=execution['matmul_precision'],
            teacher_name=teacher_name,
            target_accuracy=args.target_accuracy,continue_until_target=continue_until_target,
            learning_rate=optimizer.param_groups[0]['lr'],
            phase_seconds=state['phase_seconds'],
            phase_elapsed_seconds=max(0,elapsed()-state.get('prior_elapsed_seconds',0)),
            statistics=dict(games_saved=state['games'],human_labels=0,teacher_labels=state['fresh_labels']))
        if validation is not None:payload['validation']=validation
        if expert is not None:payload['expert_validation']=expert
        if 'reference' in state:payload['expert_reference']=state['reference']
        rolling_n=sum(r['n'] for r in state['rolling'])
        payload['fresh_pretraining_accuracy']=sum(r['correct'] for r in state['rolling'])/max(rolling_n,1)
        payload['fresh_pretraining_n']=rolling_n
        atomic_json(folder/'progress.json',payload)
        return payload
    def save():
        start=time.monotonic()
        saved_state={**state,'elapsed':elapsed()}
        torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),state=saved_state),folder/'resume.tmp')
        (folder/'resume.tmp').replace(resume)
        state['phase_seconds']['checkpoint']+=time.monotonic()-start
    try:
        lc0_anchor=None
        if getattr(args,'lc0_validation',None):
            lc0_anchor=torch.load(args.lc0_validation,weights_only=False)
        validation_path=folder/'validation.pt'
        if validation_path.exists():
            validation=torch.load(validation_path,weights_only=False)
        else:
            validation=[]
            progress('preparing_validation')
            for i in range(args.validation_games):
                sequences,_=generate_game(native,engine,ledger,args.seed,i,'validation',args.max_plies,teacher_limit)
                validation.extend(sequences)
                progress('preparing_validation')
            if not sum(int((s['teacher']!=IGNORE).sum()) for s in validation):
                raise ValueError('No unique held-out Lc0 contexts')
            torch.save(validation,folder/'validation.tmp');(folder/'validation.tmp').replace(validation_path)
        if 'reference' not in state:
            state['reference']=score(model,experts,execution['evaluation_batch_size'],device)
            atomic_json(folder/'expert-reference.json',state['reference'])
        def check():
            start=time.monotonic()
            expert=score(model,experts,execution['evaluation_batch_size'],device)
            validation_score=score(model,validation,execution['evaluation_batch_size'],device)
            anchor_score=score(model,lc0_anchor,execution['evaluation_batch_size'],device) if lc0_anchor else None
            state['phase_seconds']['validation']+=time.monotonic()-start
            bad=expert_bad(state['reference'],expert,args.expert_accuracy_drop,args.expert_ce_increase)
            state['bad_checks']=state['bad_checks']+1 if bad else 0
            rolling_n=sum(r['n'] for r in state['rolling'])
            fresh_accuracy=sum(r['correct'] for r in state['rolling'])/max(rolling_n,1)
            selection=dict(teacher=validation_score,teacher_name=teacher_name,expert=expert,updates=state['updates'],
                fresh_pretraining_accuracy=fresh_accuracy,fresh_pretraining_n=rolling_n,expert_consistent=not bad)
            if teacher=='lc0':selection['lc0']=validation_score
            if not bad and validation_score['teacher_ce']<state['best']-.001:
                state['best']=validation_score['teacher_ce'];state['best_update']=state['updates']
                model.save_native(folder/'best.bin')
                atomic_json(folder/'best-validation.json',selection)
            state['last_check_labels']=state['fresh_labels']
            save()
            row=progress(validation=validation_score,expert=expert)
            if anchor_score is not None:row['lc0_anchor_validation']=anchor_score
            with (folder/'validation.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')
            print(json.dumps(row),flush=True)
            if state['bad_checks']>=args.expert_patience:return 'expert_consistency_guard'
            if not bad and validation_score['teacher_accuracy']>=args.target_accuracy and rolling_n>=args.validate_labels and fresh_accuracy>=args.target_accuracy:
                # Lowest CE and highest top-1 accuracy can select different
                # checkpoints. Export the model that actually passed the gate.
                model.save_native(folder/'qualified.bin')
                atomic_json(folder/'qualified-validation.json',selection)
                return 'target_accuracy'
            return None
        reason=check()
        while reason is None and within_budget():
            sequences=[]
            for _ in range(args.batch_games):
                if not within_budget():break
                game_index=state['next_game'];state['next_game']+=1
                start=time.monotonic()
                rows,stats=generate_game(native,engine,ledger,args.seed,game_index,'train',args.max_plies,teacher_limit)
                state['phase_seconds']['generation']+=time.monotonic()-start
                sequences.extend(rows);state['games']+=1;state['teacher_queries']+=stats['queries']
                state['fresh_labels']+=stats['fresh']
                progress('generating_fresh_data')
            if not sequences:break
            # Prequential: score new contexts BEFORE they have ever been trained.
            start=time.monotonic()
            fresh=score(model,sequences,args.batch_games*2,device)
            state['phase_seconds']['fresh_evaluation']+=time.monotonic()-start
            state['rolling'].append(dict(n=fresh['teacher_n'],correct=fresh['teacher_accuracy']*fresh['teacher_n']))
            while len(state['rolling'])>1 and sum(r['n'] for r in state['rolling'][1:])>=args.validate_labels:
                state['rolling'].pop(0)
            training_began=time.monotonic()
            data=padded_batch(sequences,device);hidden=None
            for start in range(0,len(data['observations']),32):
                if not within_budget():break
                batch={k:v[start:start+32] for k,v in data.items()}
                fraction=min(1.,elapsed()/args.seconds)
                lr=args.final_learning_rate+.5*(args.learning_rate-args.final_learning_rate)*(1+math.cos(math.pi*fraction))
                for group in optimizer.param_groups:group['lr']=lr
                hidden,n,ce,aux=teacher_update(model,optimizer,batch,hidden,args.reconstruction_lambda)
                if n:
                    state['updates']+=1;state['last_ce']=ce;state['last_aux']=aux
            state['phase_seconds']['training']+=time.monotonic()-training_began
            # No replay buffer or epochs: discard this batch after its single pass.
            del data,sequences
            # Validation checkpoints are already frequent (about every 2,048
            # fresh labels). Writing the full model + Adam after each eight-game
            # batch needlessly stalls GPU work on shared storage. The durable
            # context ledger still excludes every generated game on a restart.
            progress()
            if state['fresh_labels']-state['last_check_labels']>=args.validate_labels:
                reason=check()
        if reason is None:reason=check() or 'time_limit'
        if not torch.equal(original_value,model.decoder.weight[-1]):
            raise ValueError('Value head changed during imitation')
        save()
        model.save_native(folder/'final.bin')
        qualified=reason=='target_accuracy'
        selected=folder/('qualified.bin' if qualified else 'best.bin')
        result=dict(status='paused' if continue_until_target and not qualified else 'complete',stop_reason=reason,updates=state['updates'],
            elapsed_seconds=elapsed(),best_update=state['best_update'],best_validation_ce=state['best'],
            fresh_teacher_labels=state['fresh_labels'],weights=str(selected),sha256=digest(selected),
            head_sha256=digest(Path(str(selected)+'.recon')),expert_reference=state['reference'],
            selected_validation=json.loads((folder/('qualified-validation.json' if qualified else 'best-validation.json')).read_text()),
            human_weight=0,lc0_weight=int(teacher=='lc0'),stockfish_weight=int(teacher=='stockfish'),
            teacher_name=teacher_name,reconstruction_lambda=args.reconstruction_lambda,
            target_accuracy=args.target_accuracy,target_reached=qualified,continue_until_target=continue_until_target)
        atomic_json(folder/'result.json',result)
        progress(reason)
        print(json.dumps(result),flush=True)
    finally:
        engine.quit();ledger.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('weights','experts','previous-cache','engine','folder'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--network',type=Path)
    p.add_argument('--teacher',choices=('lc0','stockfish'),default='lc0')
    p.add_argument('--teacher-depth',type=int,default=2);p.add_argument('--teacher-nodes',type=int,default=128)
    p.add_argument('--lc0-validation',type=Path)
    p.add_argument('--device',default='cuda');p.add_argument('--seconds',type=int,default=21600)
    p.add_argument('--learning-rate',type=float,default=.0006);p.add_argument('--final-learning-rate',type=float,default=.0001)
    p.add_argument('--reconstruction-lambda',type=float,default=.1)
    p.add_argument('--batch-games',type=int,default=8);p.add_argument('--max-plies',type=int,default=192)
    p.add_argument('--validation-games',type=int,default=16);p.add_argument('--validate-labels',type=int,default=2048)
    p.add_argument('--expert-accuracy-drop',type=float,default=.02);p.add_argument('--expert-ce-increase',type=float,default=.10)
    p.add_argument('--expert-patience',type=int,default=2);p.add_argument('--target-accuracy',type=float,default=.8)
    p.add_argument('--continue-until-target',action='store_true',
        help='Continue on fresh data beyond --seconds until the accuracy gate passes; expert guard still stops training')
    p.add_argument('--seed',type=int,default=7415)
    p.add_argument('--accelerated-engine',type=Path)
    p.add_argument('--teacher-backend',choices=('eigen','cuda','cuda-fp16'),default='eigen')
    p.add_argument('--matmul-precision',choices=('highest','high'),default='highest')
    p.add_argument('--evaluation-batch-size',type=int)
    args=p.parse_args()
    if min(args.seconds,args.batch_games,args.max_plies,args.validation_games,args.validate_labels,args.expert_patience)<1:
        p.error('Budgets, batching and stopping cadence must be positive')
    if not 0<=args.target_accuracy<=1 or args.reconstruction_lambda<0:
        p.error('Invalid accuracy target or reconstruction coefficient')
    if args.evaluation_batch_size is not None and args.evaluation_batch_size<1:
        p.error('Evaluation batch size must be positive')
    if args.teacher=='lc0' and args.network is None:p.error('Lc0 requires --network')
    if args.teacher_depth<1 or args.teacher_nodes<1:p.error('Teacher limits must be positive')
    train(args)


if __name__=='__main__':main()
