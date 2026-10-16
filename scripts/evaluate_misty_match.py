#!/usr/bin/env python3
"""Bounded, paired-color strength matches; frozen CPU inference, no PPO writes."""
import argparse
import ctypes
from datetime import datetime,timezone
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import socket
import statistics
import subprocess
import sys
import time

from misty_native import Native

ROOT=Path(__file__).resolve().parents[1]


def save(path,value):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)


def stop(process):
    if process is None or process.poll() is not None:return
    try:os.killpg(process.pid,signal.SIGTERM)
    except ProcessLookupError:return
    try:process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid,signal.SIGKILL);process.wait()


def summarize(rows):
    finished=[r for r in rows if r['status']=='complete']
    pairs={p for p in {r['pair'] for r in rows}
           if all(any(r['pair']==p and r['reconstruction_color']==c for r in finished) for c in (1,-1))}
    completed=[r for r in finished if r['pair'] in pairs]
    counts=lambda games:[sum(r['result']==v for r in games) for v in (1,0,-1)]
    n=len(completed);wins,draws,losses=counts(completed)
    by_color={c:counts([r for r in completed if r['reconstruction_color']==sign])
              for c,sign in [('white',1),('black',-1)]}
    return dict(games_completed=n,wins=wins,draws=draws,losses=losses,
        win_rate=wins/n if n else None,by_color=by_color,
        failed_games=len(rows)-len(finished),unpaired_finished_games=len(finished)-n,
        mean_plies=statistics.mean(r['plies'] for r in completed) if n else None,complete_pairs=len(pairs))


def game(native,policy,stream,client,pair,color,seed,deadline,move_timeout,max_plies,log):
    board=native.lib.game_create();native.lib.cpu_policy_reset(policy)
    rng=ctypes.c_uint64(((seed&0xffffffff)<<32)^((pair+1)*0x9e3779b97f4a7c15)&0xffffffffffffffff)
    own_ply=-1;own_move=own_view='-';began=time.monotonic();moves=[];misty_color=-color
    row=dict(pair=pair,reconstruction_color=color,seed=seed,status='incomplete')
    try:
        while True:
            meta=native.metadata(board)
            if meta[5]:
                row.update(status='complete',result=meta[6]*color,plies=meta[3],winner=meta[6]);break
            if time.monotonic()>=deadline:raise TimeoutError('Trial wall-clock budget exhausted')
            turn,ply=meta[0],meta[3]
            # Advance the reconstruction RNN on every ply, including NOOP turns.
            action=native.lib.cpu_policy_sample(policy,board,color,ctypes.byref(rng))
            legal=native.moves(board,turn)
            if turn==misty_color:
                wire=','.join(str(a)+':'+u for u,a in legal.items())
                line=f'match {pair*2+(color==-1)} {misty_color} {ply} {own_ply} {own_move} {own_view} {native.view(board,misty_color)} {wire}\n'
                client.settimeout(min(move_timeout,max(.001,deadline-time.monotonic())))
                stream.write(line.encode());answer=stream.readline()
                if not answer:raise RuntimeError('Misty worker disconnected')
                action=int(answer)
                if action<0:raise RuntimeError('Misty worker returned an error')
            if action not in legal.values():raise RuntimeError('Selected action is outside native legal mask')
            uci=next(u for u,a in legal.items() if a==action)
            if native.lib.game_step(board,action,max_plies)<0:raise RuntimeError('Native referee rejected move')
            moves.append(dict(ply=ply,color=turn,uci=uci,player='reconstruction' if turn==color else 'misty'))
            if turn==misty_color:own_ply=ply+1;own_move=uci;own_view=native.view(board,misty_color)
            if len(moves)%10==0:
                print(json.dumps(dict(event='game_progress',pair=pair,color=color,plies=len(moves),seconds=round(time.monotonic()-began,2))),flush=True)
    except (OSError,ValueError,RuntimeError,TimeoutError) as error:
        row.update(status='failed',error=str(error),plies=native.metadata(board)[3])
    finally:
        native.lib.bridge_free(board)
    row.update(wall_seconds=time.monotonic()-began,moves=moves)
    with log.open('a') as output:output.write(json.dumps(row)+'\n')
    print(json.dumps({k:v for k,v in row.items() if k!='moves'}),flush=True)
    return row


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',type=Path,required=True);p.add_argument('--bot-id',required=True)
    p.add_argument('--stockfish',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--games',type=int,default=32);p.add_argument('--budget',type=float,default=.1)
    p.add_argument('--seconds',type=float,default=600);p.add_argument('--move-timeout',type=float,default=60)
    p.add_argument('--belief-cap',type=int,default=100000);p.add_argument('--seed',type=int,default=918731)
    args=p.parse_args()
    if args.games<2 or args.games%2:p.error('Request a positive even number of games')
    directory=args.output.resolve();directory.mkdir(parents=True,exist_ok=False)
    inputs=dict(at=datetime.now(timezone.utc).isoformat(),bot=args.bot_id,weights=str(args.weights),
        sha256=hashlib.sha256(args.weights.read_bytes()).hexdigest(),games=args.games,seed=args.seed,
        budget=args.budget,belief_cap=args.belief_cap,profile='v1.6',rust=True,
        cpu_affinity=sorted(os.sched_getaffinity(0)),policy='stochastic masked PPO; RNN observes every ply',
        rules='Native immediate king-exposure loss; Misty search assumes king capture',
        stockfish=str(args.stockfish),stockfish_depth=1,production_training_mutation=False)
    inputs['misty_commit']=json.loads((ROOT/'config/misty_experiment.json').read_text())['upstream_commit']
    inputs['bridge_sha256']=hashlib.sha256((ROOT/'build/misty_bridge.so').read_bytes()).hexdigest()
    save(directory/'inputs.json',inputs)
    native=Native();policy=native.lib.cpu_policy_create(str(args.weights).encode())
    began=time.monotonic();deadline=began+args.seconds;rows=[]
    environment=dict(os.environ,FOW_REQUIRE_RUST='1',RAYON_NUM_THREADS='1',
        OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    try:
        for pair in range(args.games//2):
            if time.monotonic()>=deadline:break
            server=None;sock=Path(f'/tmp/dc-strength-{os.getpid()}-{pair}.sock')
            command=[sys.executable,'-u',str(ROOT/'scripts/darkchess_misty_worker.py'),
                '--socket',str(sock),'--stockfish',str(args.stockfish),'--budget',str(args.budget),
                '--profile','v1.6','--belief-cap',str(args.belief_cap),'--seed',str(args.seed+pair),
                '--max-sessions','1','--telemetry',str(directory/f'misty-{pair:03d}.jsonl')]
            try:
                with (directory/f'worker-{pair:03d}.log').open('w') as output:
                    server=subprocess.Popen(command,cwd=ROOT,env=environment,stdout=output,
                        stderr=subprocess.STDOUT,start_new_session=True)
                until=time.monotonic()+30
                while not sock.exists():
                    if server.poll() is not None or time.monotonic()>until:raise RuntimeError('Misty worker failed to start')
                    time.sleep(.05)
                for color in (1,-1):
                    if time.monotonic()>=deadline:break
                    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as client:
                        client.settimeout(min(args.move_timeout,max(.01,deadline-time.monotonic())))
                        client.connect(str(sock))
                        with client.makefile('rwb',buffering=0) as stream:
                            row=game(native,policy,stream,client,pair,color,args.seed+pair,deadline,args.move_timeout,10000,directory/'games.jsonl')
                    rows.append(row)
                    save(directory/'summary.json',dict(bot=args.bot_id,budget=args.budget,
                        elapsed_seconds=time.monotonic()-began,**summarize(rows)))
                    if row['status']!='complete':break
                if rows and rows[-1]['status']!='complete':break  # Investigate adapter faults before more games.
            finally:
                stop(server);sock.unlink(missing_ok=True)
    finally:native.lib.cpu_policy_destroy(policy)
    telemetry=[]
    for path in directory.glob('misty-*.jsonl'):
        telemetry.extend(json.loads(line) for line in path.read_text().splitlines())
    decisions=[r for r in telemetry if 'service_seconds' in r]
    timing=sorted(r['service_seconds'] for r in decisions)
    summary=dict(bot=args.bot_id,budget=args.budget,elapsed_seconds=time.monotonic()-began,
        **summarize(rows),misty_decisions=len(decisions),misty_errors=[r for r in telemetry if 'error' in r],
        mean_move_seconds=statistics.mean(timing) if timing else None,
        p95_move_seconds=timing[max(0,math.ceil(.95*len(timing))-1)] if timing else None,
        belief_capped_moves=sum(r.get('belief_capped',False) for r in decisions))
    save(directory/'summary.json',summary);print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
