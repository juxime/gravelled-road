#!/usr/bin/env python3
"""Independent fog-only Misty games against a frozen CPU policy.

This collector produces offline imitation data; it does not feed stale PPO
rollouts into the live learner. Its process may be stopped without affecting PPO.
"""
import argparse
import json
from pathlib import Path
import socket
import time

from misty_native import Native


def collect(socket_path,weights,seconds,max_plies=10000,private_output=None):
    native=Native();policy=native.lib.cpu_policy_create(str(weights).encode())
    started=time.monotonic();plies=decisions=games=0
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as client:
        client.connect(str(socket_path));stream=client.makefile('rwb',buffering=0)
        game=None
        try:
            while time.monotonic()-started<seconds:
                if game is None or native.metadata(game)[5]:
                    if game:native.lib.bridge_free(game)
                    games+=1;game=native.lib.game_create();native.lib.cpu_policy_reset(policy)
                    color=1 if games%2 else -1;own_ply=-1;own_move=own_view='-'
                meta=native.metadata(game);turn,ply=meta[0],meta[3]
                private_row=dict(episode='collector:'+str(games),color=color,ply=ply,
                    observation=native.encode(game,color),board_targets=native.targets(game,color))
                frozen=native.lib.cpu_policy_action(policy,game,-color)
                if turn==color:
                    legal=native.moves(game,color);wire=','.join(str(a)+':'+u for u,a in legal.items())
                    line=f'collector {games} {color} {ply} {own_ply} {own_move} {own_view} {native.view(game,color)} {wire}\n'
                    stream.write(line.encode());answer=stream.readline()
                    if not answer:raise RuntimeError('Misty worker disconnected')
                    action=int(answer)
                    if action not in legal.values():raise RuntimeError('Invalid Misty response')
                    chosen=next(u for u,a in legal.items() if a==action);decisions+=1
                else:action=frozen
                if private_output:
                    private_row['teacher_action']=action if turn==color else -100
                    private_row['legal_actions']=list(legal.values()) if turn==color else [4672]
                    private_output.write(json.dumps(private_row,separators=(',',':'))+'\n')
                    private_output.flush()
                if native.lib.game_step(game,action,max_plies)<0:raise RuntimeError('Native illegal move')
                plies+=1
                if turn==color:
                    own_ply=ply+1;own_move=chosen;own_view=native.view(game,color)
        finally:
            if game:native.lib.bridge_free(game)
            native.lib.cpu_policy_destroy(policy)
    return dict(games_started=games,misty_decisions=decisions,environment_steps=plies,wall_seconds=time.monotonic()-started)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--socket',type=Path,required=True)
    p.add_argument('--weights',type=Path,required=True);p.add_argument('--seconds',type=float,default=30)
    p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    with args.output.with_suffix('.targets.jsonl').open('w') as targets:
        result=collect(args.socket,args.weights,args.seconds,private_output=targets)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)
