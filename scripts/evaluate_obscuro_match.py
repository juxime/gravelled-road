#!/usr/bin/env python3
"""Frozen reconstruction versus a fog-only Obscuro process; never writes PPO state."""
import argparse
import ctypes
from datetime import datetime,timezone
import hashlib
import json
import math
import os
from pathlib import Path
import selectors
import shutil
import signal
import statistics
import subprocess
import time

from misty_native import Native
from evaluate_misty_match import summarize

ROOT=Path(__file__).resolve().parents[1]
NODE=ROOT.parents[1]/'.deps/node/bin/node'

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):
    temp=p.with_suffix('.tmp');temp.write_text(json.dumps(v,indent=2)+'\n');temp.replace(p)

class Opponent:
    def __init__(self,folder,timeout,overrides=None):
        self.timeout=timeout;self.log=(folder/'obscuro.stderr').open('w')
        env=dict(os.environ,OBSCURO_CACHE_DIR=str(folder/'cache'),**(overrides or {}))
        self.process=subprocess.Popen([str(NODE),'--max-old-space-size=2048',str(ROOT/'scripts/darkchess_obscuro_worker.mjs')],
          stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,text=True,bufsize=1,env=env,start_new_session=True)
        self.selector=selectors.DefaultSelector();self.selector.register(self.process.stdout,selectors.EVENT_READ)
        self.ready=self.read()
        if not self.ready.get('ready'):raise RuntimeError('Opponent did not initialize')
    def read(self):
        if not self.selector.select(self.timeout):raise TimeoutError('Obscuro move exceeded the watchdog')
        line=self.process.stdout.readline()
        if not line:raise RuntimeError('Obscuro exited; inspect obscuro.stderr')
        result=json.loads(line)
        if 'error' in result:raise RuntimeError(result['error'])
        return result
    def request(self,value):
        self.process.stdin.write(json.dumps(value)+'\n');self.process.stdin.flush();return self.read()
    def close(self):
        if self.process.poll() is None:
            os.killpg(self.process.pid,signal.SIGTERM)
            try:self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:os.killpg(self.process.pid,signal.SIGKILL);self.process.wait()
        self.selector.close();self.log.close()

def play(native,policy,opponent,pair,color,seed,deadline,folder):
    board=native.lib.game_create();native.lib.cpu_policy_reset(policy)
    rng=ctypes.c_uint64((((seed&0xffffffff)<<32)^((pair+1)*0x9e3779b97f4a7c15))&0xffffffffffffffff)
    own_ply=-1;own_move=own_view='-';moves=[];decisions=[];began=time.monotonic()
    row=dict(pair=pair,reconstruction_color=color,seed=seed,status='incomplete')
    try:
        opponent.request(dict(command='new_game',color=-color,seed=seed))
        while True:
            meta=native.metadata(board)
            if meta[5]:
                row.update(status='complete',result=meta[6]*color,plies=meta[3],winner=meta[6]);break
            if time.monotonic()>=deadline:raise TimeoutError('Experiment wall-clock budget exhausted')
            turn,ply=meta[0],meta[3]
            action=native.lib.cpu_policy_sample(policy,board,color,ctypes.byref(rng))
            legal=native.moves(board,turn)
            if turn!=color:
                request=dict(command='choose',color=-color,ply=ply,view=native.view(board,-color),
                  own_ply=own_ply,own_move=own_move,own_view=own_view,
                  legal=[dict(uci=u,action=a) for u,a in legal.items()])
                answer=opponent.request(request);action=answer['action']
                decisions.append(dict(pair=pair,reconstruction_color=color,ply=ply,**answer))
                with (folder/'decisions.jsonl').open('a') as f:f.write(json.dumps(decisions[-1])+'\n')
            if action not in legal.values():raise RuntimeError('Action outside native mask')
            uci=next(u for u,a in legal.items() if a==action)
            if native.lib.game_step(board,action,10000)<0:raise RuntimeError('Native rejected action')
            moves.append(dict(ply=ply,color=turn,uci=uci,player='reconstruction' if turn==color else 'obscuro'))
            if turn!=color:own_ply,own_move,own_view=ply+1,uci,native.view(board,-color)
            if len(moves)%10==0:print(json.dumps(dict(event='game_progress',pair=pair,color=color,plies=len(moves),seconds=round(time.monotonic()-began,2))),flush=True)
    except (ValueError,RuntimeError,TimeoutError,OSError) as error:
        row.update(status='failed',error=str(error),plies=native.metadata(board)[3])
    finally:native.lib.bridge_free(board)
    row.update(wall_seconds=time.monotonic()-began,moves=moves)
    with (folder/'games.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    print(json.dumps({k:v for k,v in row.items() if k!='moves'}),flush=True)
    return row,decisions

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--bot-id',required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--games',type=int,default=16);p.add_argument('--seconds',type=int,default=1800)
    p.add_argument('--move-timeout',type=int,default=60);p.add_argument('--seed',type=int,default=731337)
    p.add_argument('--cpu-cores',type=int,default=2)
    p.add_argument('--search-ms',type=int);p.add_argument('--worlds',type=int);p.add_argument('--depth',type=int)
    a=p.parse_args()
    if a.games<2 or a.games%2:p.error('Use an even game count')
    if a.cpu_cores<1:p.error('Use a positive CPU core count')
    cores={}
    for cpu in sorted(os.sched_getaffinity(0)):
        t=Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
        key=tuple(int((t/n).read_text()) for n in ('physical_package_id','core_id'))
        cores.setdefault(key,[]).append(cpu)
    os.sched_setaffinity(0,[cpu for group in list(cores.values())[:a.cpu_cores] for cpu in group])
    folder=a.output.resolve();folder.mkdir(parents=True,exist_ok=False);(folder/'inputs').mkdir()
    target=folder/'inputs/reconstruction.bin';shutil.copyfile(a.weights,target)
    sidecar=Path(str(a.weights)+'.recon')
    if sidecar.exists():shutil.copyfile(sidecar,str(target)+'.recon')
    assert target.stat().st_size==23996416 and digest(target)==digest(a.weights)
    overrides={key:str(value) for key,value in [('OBSCURO_SEARCH_MS',a.search_ms),('OBSCURO_WORLDS',a.worlds),('OBSCURO_DEPTH',a.depth)] if value is not None}
    native=Native();policy=native.lib.cpu_policy_create(str(target).encode());opponent=None
    rows=[];decisions=[];began=time.monotonic();deadline=began+a.seconds
    try:
        opponent=Opponent(folder,a.move_timeout,overrides)
        save(folder/'inputs.json',dict(at=datetime.now(timezone.utc).isoformat(),bot=a.bot_id,
          source=str(a.weights),sha256=digest(target),games=a.games,seed=a.seed,
          rules='native immediate king-exposure loss; native 3-fold/50-move/10000-ply draws',
          rnn='both active and inactive ply observations; reset only between games',
          opponent_inputs='fog view, own action and resulting fog view, native legal-action mask only',
          opponent=opponent.ready,patch_sha256=digest(ROOT/'patches/native-visibility.patch'),
          bridge_sha256=digest(ROOT/'build/misty_bridge.so'),cpu_affinity=sorted(os.sched_getaffinity(0)),
          production_training_mutation=False))
        for pair in range(a.games//2):
            for color in (1,-1):
                if time.monotonic()>=deadline:break
                row,more=play(native,policy,opponent,pair,color,a.seed+pair,deadline,folder)
                rows.append(row);decisions.extend(more)
                save(folder/'summary.json',dict(bot=a.bot_id,**summarize(rows),elapsed_seconds=time.monotonic()-began))
                if row['status']!='complete':break
            if rows and rows[-1]['status']!='complete':break
    finally:
        if opponent:opponent.close()
        native.lib.cpu_policy_destroy(policy)
    times=sorted(d['seconds'] for d in decisions);result=dict(bot=a.bot_id,**summarize(rows),
      elapsed_seconds=time.monotonic()-began,obscuro_decisions=len(decisions),
      mean_move_seconds=statistics.mean(times) if times else None,
      p95_move_seconds=times[max(0,math.ceil(.95*len(times))-1)] if times else None,
      exact_belief_moves=sum(d['exact'] for d in decisions),sampled_belief_moves=sum(d['sampled'] for d in decisions),
      leaf_stats={k:sum(d['leaf_stats'][k] for d in decisions) for k in (decisions[0]['leaf_stats'] if decisions else [])})
    save(folder/'summary.json',result);print(json.dumps(result),flush=True)
    return 0 if result['games_completed']==a.games else 1

if __name__=='__main__':raise SystemExit(main())
