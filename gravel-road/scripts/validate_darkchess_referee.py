#!/usr/bin/env python3
"""Compare the native engine with a separately downloaded official MIT referee.

The starter referee is an external test oracle and is not included in submissions.
Source: https://www.mit.edu/~6.7980/fow/starter/starter.zip
"""
import argparse
import importlib.util
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_darkchess import Native


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("referee", type=Path)
    parser.add_argument("--games", type=int, default=200)
    args = parser.parse_args()
    if args.games < 1:
        parser.error("--games must be positive")
    spec = importlib.util.spec_from_file_location("mit_referee", args.referee)
    referee = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(referee)
    native = Native()
    rng = random.Random(129)
    plies = 0
    for _ in range(args.games):
        board, game = referee.FowBoard(), native.lib.game_create()
        counts = {referee.position_key(board): 1}
        try:
            for ply in range(1000):
                expected = {move.uci(): move for move in referee.fow_moves(board)}
                actual = native.moves(game, board.turn)
                assert set(actual) == set(expected), (board.fen(), set(actual) ^ set(expected))
                for color in (True, False):
                    assert native.view(game, color) == referee.observation(board, color), board.fen()
                uci = rng.choice(sorted(expected))
                assert native.lib.game_step(game, actual[uci], 1000) == 0
                board.push(expected[uci])
                key = referee.position_key(board)
                counts[key] = counts.get(key, 0) + 1
                result = referee.outcome(board, counts)
                cells, metadata = native.read(game)
                for square in range(64):
                    piece = board.piece_at(square)
                    assert cells[square] == (0 if piece is None else piece.piece_type * (1 if piece.color else -1))
                if result is not None:
                    winner = {"1-0": 1, "0-1": -1, "1/2-1/2": 0}[result[0]]
                    assert metadata[5:7] == [1, winner], (board.fen(), result, metadata)
                else:
                    assert not metadata[5] or ply == 999, (board.fen(), metadata)
                plies += 1
                if metadata[5]:
                    break
        finally:
            native.lib.bridge_free(game)
    print(json.dumps({"games": args.games, "plies": plies, "status": "passed", "oracle": str(args.referee)}))


if __name__ == "__main__":
    main()
