"""Paired-color, CPU-only match: native recurrent PPO versus frozen GitHub P6."""
import argparse
import ctypes
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import selectors
import shutil
import signal
import statistics
import subprocess
import sys
import time

from misty_native import Native
from evaluate_misty_match import summarize

ROOT=Path(__file__).resolve().parents[1]
NODE=ROOT.parents[1]/'.deps/node/bin/node'
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(path,value):
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)

class Opponent:
    def __init__(self,folder,backend):
        self.log=(folder/'p6.stderr').open('w')
        command=[sys.executable,str(ROOT/'scripts/darkchess_p6_native_worker.py')] if backend=='native' else [str(NODE),str(ROOT/'scripts/darkchess_p6_worker.mjs')]
        self.process=subprocess.Popen([*command,str(folder/'inputs/p6.bin'),str(folder/'inputs/p6.json')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,text=True,bufsize=1,start_new_session=True)
        self.selector=selectors.DefaultSelector();self.selector.register(self.process.stdout,selectors.EVENT_READ)
        self.ready=self.read()
    def read(self):
        if not self.selector.select(60):raise TimeoutError('P6 move watchdog expired')
        line=self.process.stdout.readline()
        if not line:raise RuntimeError('P6 worker exited')
        answer=json.loads(line)
        if 'error' in answer:raise RuntimeError(answer['error'])
        return answer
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
    began=time.monotonic();moves=[];row=dict(pair=pair,reconstruction_color=color,seed=seed,status='incomplete')
    try:
        opponent.request(dict(command='new_game',color=-color,seed=seed))
        while True:
            meta=native.metadata(board)
            if meta[5]:
                row.update(status='complete',result=meta[6]*color,winner=meta[6],plies=meta[3]);break
            if time.monotonic()>deadline:raise TimeoutError('Match wall-clock limit reached')
            turn,ply=meta[0],meta[3];legal=native.moves(board,turn)
            # The flat PPO model advances once per ply; P6 advances twice,
            # following its native pick/place decision clock on both seats.
            action=native.lib.cpu_policy_sample(policy,board,color,ctypes.byref(rng))
            answer=opponent.request(dict(command='step',color=-color,turn=turn,ply=ply,
                observation=native.encode(board,-color),legal=[dict(uci=u,action=a) for u,a in legal.items()] if turn==-color else []))
            if answer['forwards']!=2*(ply+1):raise RuntimeError('Incorrect P6 recurrent clock')
            with (folder/'decisions.jsonl').open('a') as stream:stream.write(json.dumps(dict(pair=pair,color=color,ply=ply,**answer))+'\n')
            if turn==-color:action=answer['action']
            if action not in legal.values():raise RuntimeError('Action outside native legal mask')
            uci=next(u for u,a in legal.items() if a==action)
            if native.lib.game_step(board,action,10000)<0:raise RuntimeError('Native referee rejected move')
            moves.append(dict(ply=ply,color=turn,uci=uci,player='reconstruction' if turn==color else 'P6'))
            if len(moves)%20==0:print(json.dumps(dict(event='progress',pair=pair,color=color,plies=len(moves))),flush=True)
    except (RuntimeError,ValueError,TimeoutError,OSError) as error:
        row.update(status='failed',error=str(error),plies=native.metadata(board)[3])
    finally:native.lib.bridge_free(board)
    row.update(seconds=time.monotonic()-began,moves=moves)
    with (folder/'games.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')
    print(json.dumps({k:v for k,v in row.items() if k!='moves'}),flush=True)
    return row

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights',type=Path,required=True);parser.add_argument('--p6-weights',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--bot-id',required=True)
    parser.add_argument('--games',type=int,default=16);parser.add_argument('--seconds',type=int,default=900)
    parser.add_argument('--seed',type=int,default=918731)
    parser.add_argument('--start-pair',type=int,default=0)
    parser.add_argument('--p6-backend',choices=['js','native'],default='js')
    parser.add_argument('--seed-style',choices=['hashed','legacy'],default='hashed')
    args=parser.parse_args()
    if args.games<2 or args.games%2:parser.error('Use an even positive game count')
    cores={}
    for cpu in sorted(os.sched_getaffinity(0)):
        base=Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
        key=tuple(int((base/name).read_text()) for name in ('physical_package_id','core_id'))
        cores.setdefault(key,[]).append(cpu)
    os.sched_setaffinity(0,[cpu for group in list(cores.values())[:2] for cpu in group])
    folder=args.output.resolve();folder.mkdir(parents=True,exist_ok=False);(folder/'inputs').mkdir()
    for source,target in [(args.weights,'reconstruction.bin'),(args.p6_weights,'p6.bin'),(ROOT/'config/p6_checkpoint.json','p6.json')]:
        shutil.copyfile(source,folder/'inputs'/target)
        if digest(source)!=digest(folder/'inputs'/target):raise RuntimeError('Model snapshot changed')
    sidecar=Path(str(args.weights)+'.recon')
    if sidecar.exists():shutil.copyfile(sidecar,folder/'inputs/reconstruction.bin.recon')
    native=Native();policy=native.lib.cpu_policy_create(str(folder/'inputs/reconstruction.bin').encode());opponent=None
    rows=[];began=time.monotonic()
    try:
        opponent=Opponent(folder,args.p6_backend)
        save(folder/'inputs.json',dict(at=datetime.now(timezone.utc).isoformat(),bot=args.bot_id,
            source=str(args.weights),reconstruction_sha256=digest(folder/'inputs/reconstruction.bin'),
            p6=opponent.ready,p6_runtime_sha256=digest(ROOT/'vendor/p6-browser-runtime/p6-policy.mjs'),
            games=args.games,seed=args.seed,start_pair=args.start_pair,cpu_affinity=sorted(os.sched_getaffinity(0)),
            p6_backend=args.p6_backend,p6_native_library_sha256=digest(ROOT/'build/p6_runtime.so') if args.p6_backend=='native' else None,
            seed_style=args.seed_style,
            recurrent_clocks='PPO once/ply; P6 twice/ply, including inactive decisions; reset between games',
            rules='native immediate king-exposure loss, 3-fold, 50-move, 10000-ply cap',
            information='each model receives its own fog observation and legal mask only',
            production_training_mutation=False,github_mutation=False))
        for pair in range(args.start_pair,args.start_pair+args.games//2):
            # Adjacent raw LCG seeds have correlated first draws. Hash the
            # pair's seed before either model is initialized, sharing it only
            # across the two colors within the pair.
            seed=int.from_bytes(hashlib.sha256(f'{args.seed}:{pair}'.encode()).digest()[:4],'little') if args.seed_style=='hashed' else args.seed+pair
            for color in [1,-1]:
                row=play(native,policy,opponent,pair,color,seed,began+args.seconds,folder);rows.append(row)
                save(folder/'summary.json',dict(bot=args.bot_id,elapsed_seconds=time.monotonic()-began,**summarize(rows)))
                if row['status']!='complete':break
            if rows[-1]['status']!='complete':break
    finally:
        if opponent:opponent.close()
        native.lib.cpu_policy_destroy(policy)
    decisions=[json.loads(line) for line in (folder/'decisions.jsonl').read_text().splitlines()]
    active=[r['seconds'] for r in decisions if r['active']]
    result=dict(bot=args.bot_id,elapsed_seconds=time.monotonic()-began,**summarize(rows),
        p6_mean_move_seconds=statistics.mean(active) if active else None,
        p6_total_inference_seconds=sum(r['seconds'] for r in decisions))
    save(folder/'summary.json',result);print(json.dumps(result),flush=True)
    return 0 if result['games_completed']==args.games else 1

if __name__=='__main__':raise SystemExit(main())
