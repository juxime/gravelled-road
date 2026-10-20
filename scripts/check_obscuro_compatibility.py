"""Compare upstream visibility, pseudo-legal moves and native stopping rules."""
import argparse
import json
from pathlib import Path
import random
import subprocess

import chess
from misty_native import Native

ROOT=Path(__file__).resolve().parents[1]
NODE=ROOT.parents[1]/'.deps/node/bin/node'

def check(samples=1000):
    native=Native();game=native.lib.game_create();rng=random.Random(77163)
    fens=[chess.STARTING_FEN,'r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1',
      '4k1r1/8/8/8/8/8/8/4K2R w K - 0 1',
      '4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2',
      '4k3/8/8/8/3Pp3/8/8/4K3 b - d3 0 2',
      '4k3/P7/8/8/8/8/7p/4K3 w - - 0 1',
      '4k3/8/8/8/4p3/4P3/8/4K3 w - - 0 1']
    board=chess.Board()
    for _ in range(samples):
        if board.is_game_over() or board.ply()>160:board=chess.Board()
        fens.append(board.fen(en_passant='fen'));board.push(rng.choice(list(board.legal_moves)))
    p=subprocess.Popen([str(NODE),str(ROOT/'scripts/obscuro_probe.mjs')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
    output,_=p.communicate(''.join(json.dumps(dict(fen=fen))+'\n' for fen in fens),timeout=60)
    assert p.returncode==0;rows=[json.loads(l) for l in output.splitlines()];assert len(rows)==len(fens)
    errors=[]
    try:
        for fen,row in zip(fens,rows):
            board=chess.Board(fen);native.set_board(game,board)
            if 'error' in row:errors.append(dict(fen=fen,**row));continue
            expected=set(native.moves(game,1 if board.turn else -1));actual=set(row['moves'])
            if expected!=actual:errors.append(dict(kind='moves',fen=fen,native_only=sorted(expected-actual),obscuro_only=sorted(actual-expected)))
            for color,label in [(1,'white'),(-1,'black')]:
                if native.view(game,color)!=row['views'][label]:errors.append(dict(kind='visibility',fen=fen,color=color,native=native.view(game,color),obscuro=row['views'][label]))
    finally:native.lib.bridge_free(game)
    return dict(positions=len(fens),perspective_checks=2*len(fens),compatible=not errors,mismatches=errors)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--samples',type=int,default=1000);p.add_argument('--output',type=Path);a=p.parse_args();r=check(a.samples)
    if a.output:a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(r,indent=2)+'\n')
    print(json.dumps(r,indent=2));raise SystemExit(0 if r['compatible'] else 1)
