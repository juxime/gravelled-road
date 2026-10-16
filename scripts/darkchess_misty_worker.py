#!/usr/bin/env python3
"""Isolated Misty/Rust opponent service; input is fog-only native observations.

Stockfish evaluates inferred worlds, never a privileged board supplied by PPO.
Labels contain complete perspective observation sequences, with -100 on off-turn
plies, and are suitable for the existing recurrent imitation trainer.
"""
import argparse
import json
import os
from pathlib import Path
import socketserver
import threading
import time
import traceback


def encode(view, color, ply):
    if len(view)!=64 or any(ch not in '?-PNBRQKpnbrqk' for ch in view):
        raise ValueError('Invalid fog observation')
    result=[0.0]*899
    for square in range(64):
        ch=view[square^(56 if color==-1 else 0)]
        if ch=='?':code=13
        elif ch=='-':code=0
        else:
            piece=' pnbrqk'.index(ch.lower())*(1 if ch.isupper() else -1)*color
            code=piece if piece>0 else 6-piece
        result[square*14+code]=1.0
    result[896]=ply/1000.0
    result[897]=float(ply%2==(color==-1))
    result[898]=1.0
    return result


class Sessions:
    def __init__(self,args):
        os.environ['FOW_REQUIRE_RUST']='1'
        os.environ['RAYON_NUM_THREADS']='1'
        os.environ['FOW_STOCKFISH']=str(args.stockfish)
        from fow_chess import rust_health
        rust_health.require(strict=True)
        from fow_chess.engine_profile import PROFILES
        self.profile=PROFILES[args.profile]
        self.args=args;self.sessions={};self.lock=threading.Lock()
        self.output=args.telemetry.open('a',buffering=1)
        self.labels=args.labels.open('a',buffering=1) if args.labels else None

    def observation(self,view,session,opp):
        import chess
        from fow_chess.observation import Observation
        visible=chess.SquareSet(sum(1<<i for i,ch in enumerate(view) if ch!='?'))
        pieces={i:chess.Piece.from_symbol(ch) for i,ch in enumerate(view) if ch not in '?-'}
        lost=[]
        if opp:
            own=lambda v:{i for i,ch in enumerate(v) if ch not in '?-' and ch.isupper()==(session['color']==1)}
            lost=list(own(session['last_view'])-own(view))
            if len(lost)>1:raise ValueError('More than one own piece disappeared')
        capture=lost[0] if lost else None
        landing=capture if capture is not None and view[capture] not in '?-' else None
        return Observation(visible,pieces,capture,landing)

    def record(self,key,epoch,session,view,ply,action=-100,legal=(),**extra):
        if self.labels:
            self.labels.write(json.dumps(dict(episode=key+':'+epoch,color=session['color'],
                ply=ply,observation=encode(view,session['color'],ply),teacher_action=action,
                legal_actions=list(legal),**extra),separators=(',',':'))+'\n')

    def request(self,line):
        import chess
        from fow_chess.selfplay import PerspectiveView
        started=time.perf_counter();cpu=time.process_time()
        key,epoch,color,ply,own_ply,own_move,own_view,view,legal_text=line.decode().strip().split()
        color,ply,own_ply=map(int,(color,ply,own_ply))
        if color not in (1,-1) or ply<0 or own_ply < -1 or own_ply>ply:
            raise ValueError('Invalid perspective/ply metadata')
        encode(view,color,ply)
        if own_ply>=0:encode(own_view,color,own_ply)
        legal={chess.Move.from_uci(uci):int(action) for action,uci in
            (entry.split(':') for entry in legal_text.split(','))}
        current=self.sessions.get(key)
        cold=current is None or current['epoch']!=epoch
        initialization=0
        if cold:
            if current:current['strategy']._engine.close()
            elif len(self.sessions)>=self.args.max_sessions:raise RuntimeError('Session limit reached')
            strategy=self.profile.build_strategy(seed=self.args.seed,time_budget_seconds=self.args.budget,
                p_max_size=self.args.belief_cap,capture_telemetry=False)
            strategy.reset(color==1,game_id=str(color)+':'+epoch)
            # This starting board is public game setup, not a live true board.
            from fow_chess.visibility import visible_squares
            initial=chess.Board();mask=visible_squares(initial,color==1)
            # Avoid disclosing initial hidden pieces even though setup is public.
            initial_view=''.join((initial.piece_at(i).symbol() if initial.piece_at(i) else '-')
                if i in mask else '?' for i in range(64))
            current=dict(epoch=epoch,color=color,strategy=strategy,last_own=-1,last_view=initial_view)
            self.sessions[key]=current
            if ply>0:self.record(key,epoch,current,initial_view,0)
            initialization=time.perf_counter()-started
        strategy=current['strategy'];observe_started=time.perf_counter()
        if own_ply>=0 and own_ply>current['last_own']:
            strategy.observe_own_move(chess.Move.from_uci(own_move),self.observation(own_view,current,False))
            current.update(last_own=own_ply,last_view=own_view)
            self.record(key,epoch,current,own_view,own_ply)
        if ply>0:
            strategy.observe_opp_move(self.observation(view,current,True))
            current['last_view']=view
        observe_seconds=time.perf_counter()-observe_started
        visible=chess.SquareSet(sum(1<<i for i,ch in enumerate(view) if ch!='?'))
        pieces={i:chess.Piece.from_symbol(ch) for i,ch in enumerate(view) if ch not in '?-'}
        context=PerspectiveView(color==1,list(legal),visible,pieces)
        choose_started=time.perf_counter();move=strategy.pick_move(context)
        choose_seconds=time.perf_counter()-choose_started
        if move not in legal:raise RuntimeError('Misty chose a move outside the native mask: '+move.uci())
        engine=strategy._engine
        if not engine.enumerator.uses_rust_state:raise RuntimeError('Misty is not using Rust belief state')
        if not strategy._use_rust_tree or engine._eq_engine is None:
            raise RuntimeError('Misty is not using its Rust search tree')
        row=dict(at=time.time(),session=key,epoch=epoch,color=color,ply=ply,budget=self.args.budget,
            action=legal[move],uci=move.uci(),belief_size=engine.enumerator.size,
            belief_capped=engine.enumerator.last_was_downsampled,cold=cold,
            initialization_seconds=initialization,observe_seconds=observe_seconds,
            choose_seconds=choose_seconds,service_seconds=time.perf_counter()-started,
            cpu_seconds=time.process_time()-cpu,rust=True,rust_tree=True)
        self.record(key,epoch,current,view,ply,legal[move],legal.values(),uci=move.uci(),budget=self.args.budget)
        self.output.write(json.dumps(row)+'\n')
        return str(legal[move]).encode()+b'\n'


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        for line in self.rfile:
            try:
                with self.server.sessions.lock:answer=self.server.sessions.request(line)
            except Exception as error:
                self.server.sessions.output.write(json.dumps(dict(error=repr(error),at=time.time()))+'\n')
                traceback.print_exc();answer=b'-1\n'
            self.wfile.write(answer);self.wfile.flush()


class Server(socketserver.ThreadingUnixStreamServer):
    daemon_threads=True


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--socket',type=Path,required=True);p.add_argument('--stockfish',type=Path,required=True)
    p.add_argument('--budget',type=float,required=True);p.add_argument('--profile',default='v1.6')
    p.add_argument('--belief-cap',type=int,default=100000);p.add_argument('--seed',type=int,default=73)
    p.add_argument('--max-sessions',type=int,default=4)
    p.add_argument('--telemetry',type=Path,required=True);p.add_argument('--labels',type=Path)
    args=p.parse_args()
    if args.socket.exists():p.error('Socket already exists')
    sessions=Sessions(args)
    with Server(str(args.socket),Handler) as server:
        args.socket.chmod(0o600)
        server.sessions=sessions
        print(json.dumps(dict(ready=True,rust=True,profile=args.profile,budget=args.budget)),flush=True)
        try:server.serve_forever()
        finally:args.socket.unlink(missing_ok=True)


if __name__=='__main__':main()
