#!/usr/bin/env python3
"""Differential rule/encoding checks using native referee and Misty Rust."""
import argparse
import ctypes as c
import json
from pathlib import Path
import random

import chess
from fow_chess import rust_health
from fow_chess.rules import ChessRules
from fow_chess.visibility import visible_squares, _visible_squares_py
from darkchess_misty_worker import encode
from misty_native import Native


def check(samples=1000):
    rust_health.require(strict=True)
    n=Native();game=n.lib.game_create();rules=ChessRules();rng=random.Random(83171)
    fens=[chess.STARTING_FEN,
        'r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1',
        '4k1r1/8/8/8/8/8/8/4K2R w K - 0 1',
        '4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2',
        '4k3/8/8/8/3Pp3/8/8/4K3 b - d3 0 2',
        '4k3/P7/8/8/8/8/7p/4K3 w - - 0 1',
        '4k3/8/8/8/4p3/4P3/8/4K3 w - - 0 1',
        '4k3/8/8/8/8/8/4r3/4K3 w - - 0 1']
    board=chess.Board()
    for i in range(samples):
        if board.is_game_over() or board.ply()>=160:board=chess.Board()
        fens.append(board.fen(en_passant='fen'))
        board.push(rng.choice(list(board.legal_moves)))
    errors=[];perspectives=0;move_mismatches=0
    for fen in fens:
        board=chess.Board(fen);n.set_board(game,board)
        native=set(n.moves(game,1 if board.turn else -1))
        misty={move.uci() for move in rules.pseudo_legal_moves(board)}
        if native!=misty:
            errors.append(dict(kind='moves',fen=fen,native_only=sorted(native-misty),misty_only=sorted(misty-native)))
            move_mismatches+=1
        for color in (1,-1):
            view=n.view(game,color);visible={i for i,ch in enumerate(view) if ch!='?'}
            rust=set(visible_squares(board,color==1));python=set(_visible_squares_py(board,color==1))
            if visible!=rust or rust!=python:
                errors.append(dict(kind='visibility',fen=fen,color=color,native_only=sorted(visible-rust),misty_only=sorted(rust-visible)))
            for square,ch in enumerate(view):
                if square in visible:
                    actual=board.piece_at(square);expected=actual.symbol() if actual else '-'
                    if ch!=expected:raise AssertionError('Visible piece mismatch')
            encoded=(c.c_float*899)();n.lib.game_encode(game,color,encoded)
            if any(abs(a-b)>1e-7 for a,b in zip(encoded,encode(view,color,board.ply()))):
                raise AssertionError('Offline label observation encoding differs from PPO')
            perspectives+=1
    # Explicitly demonstrate the stopping-rule mismatch without changing it.
    board=chess.Board('4k3/8/8/8/8/8/4r3/4K3 w - - 0 1');n.set_board(game,board)
    action=n.moves(game,1)['e1f1'];n.lib.game_step(game,action,10000)
    # f1 is safe here; use a rook attack along rank instead.
    board=chess.Board('4k3/8/8/8/8/8/8/r3K3 w - - 0 1');n.set_board(game,board)
    move=chess.Move.from_uci('e1f1');action=n.moves(game,1)[move.uci()]
    n.lib.game_step(game,action,10000);board.push(move)
    termination=dict(native_done=bool(n.metadata(game)[5]),misty_terminal=rules.is_terminal(board),
        meaning='Native ends on king exposure; Misty searches until king capture')
    assert termination['native_done'] and not termination['misty_terminal']
    n.lib.bridge_free(game)
    return dict(positions=len(fens),perspective_checks=perspectives,rust_required=True,
        visibility_and_moves_compatible=not errors,move_mismatches=move_mismatches,
        mismatches=errors,termination=termination,encoding_compatible=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path);p.add_argument('--samples',type=int,default=1000)
    args=p.parse_args();result=check(args.samples);text=json.dumps(result,indent=2)+'\n'
    if args.output:args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(text)
    print(text)
