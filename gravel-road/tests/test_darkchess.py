"""Rule differential tests, partial-information parity, and real arena processes."""
import array
import ctypes as C
import importlib.util
import math
from pathlib import Path
import random
import selectors
import subprocess
import tempfile
import unittest
import zipfile

import chess

ROOT = Path(__file__).resolve().parents[1]
OBS_SIZE, ACTIONS, NOOP = 899, 4673, 4672


def oracle_moves(board, color=None):
    color = board.turn if color is None else color
    pos = board.copy(stack=False)
    if color != pos.turn:
        pos.turn, pos.ep_square = color, None
    moves = {m for m in pos.generate_pseudo_legal_moves() if not pos.is_castling(m)}
    base = 0 if color else 56
    if pos.piece_at(base + 4) == chess.Piece(chess.KING, color):
        for rook, target, empty in ((7, 6, (5, 6)), (0, 2, (1, 2, 3))):
            if (pos.castling_rights & chess.BB_SQUARES[base + rook]
                    and pos.piece_at(base + rook) == chess.Piece(chess.ROOK, color)
                    and all(pos.piece_at(base + s) is None for s in empty)):
                moves.add(chess.Move(base + 4, base + target))
    return moves


def oracle_view(board, color):
    moves = oracle_moves(board, color)
    visible = set()
    visible.update(square for square, piece in board.piece_map().items() if piece.color == color)
    for move in moves:
        visible.add(move.to_square)
        if color == board.turn and board.is_en_passant(move):
            visible.add(move.to_square - (8 if color else -8))
    return "".join("?" if square not in visible else (board.piece_at(square).symbol() if board.piece_at(square) else "-")
                   for square in range(64))


def oracle_key(board):
    ep = board.ep_square if any(board.is_en_passant(m) for m in oracle_moves(board)) else None
    return board.board_fen(), board.turn, board.castling_rights, ep


class Native:
    def __init__(self):
        (ROOT / "build").mkdir(exist_ok=True)
        subprocess.run(["gcc", "-std=c11", "-O2", "-shared", "-fPIC", "-DPUFFER_HEADLESS",
                        "-I.", "-Isrc", "tests/darkchess_bridge.c", "-lm", "-o", "build/darkchess_test.so"],
                       cwd=ROOT, check=True)
        self.lib = C.CDLL(str(ROOT / "build/darkchess_test.so"))
        ptr, integer, floats = C.c_void_p, C.c_int, C.POINTER(C.c_float)
        signatures = {
            "learner_row": ([integer, integer, integer], integer),
            "learner_minibatches": ([integer, integer, integer, integer, C.c_float], integer),
            "encoded_ply": ([integer], C.c_float),
            "bridge_free": ([ptr], None), "game_create": ([], ptr),
            "game_set": ([ptr, C.POINTER(C.c_int8), integer, integer, integer, integer, integer], None),
            "game_moves": ([ptr, integer, C.POINTER(integer), C.c_void_p], integer),
            "game_step": ([ptr, integer, integer], integer), "game_view": ([ptr, integer, C.c_void_p], None),
            "game_read": ([ptr, C.POINTER(C.c_int8), C.POINTER(integer)], None),
            "game_key": ([ptr, C.c_void_p], None),
            "tracker_create": ([integer], ptr), "tracker_observe": ([ptr, C.c_char_p], integer),
            "tracker_moves": ([ptr, C.POINTER(integer), C.c_void_p], integer),
            "tracker_record": ([ptr, integer], None), "tracker_encode": ([ptr, C.c_float, floats], None),
            "env_create": ([integer, integer], ptr), "env_step": ([ptr, C.c_float, C.c_float], None),
            "env_observation": ([ptr, integer], floats), "env_mask": ([ptr, integer], C.POINTER(C.c_ubyte)),
            "scheduled_beta": ([C.c_float, C.c_float, integer], C.c_float), "env_color": ([ptr, integer], integer),
            "env_reward": ([ptr, integer], C.c_float), "env_terminal": ([ptr, integer], C.c_float),
            "env_ply": ([ptr], integer), "env_invalids": ([ptr], C.c_float), "env_reset": ([ptr], None),
            "env_random_opponents": ([ptr, C.c_float], None), "env_has_random_opponent": ([ptr], integer),
        }
        for name, (args, result) in signatures.items():
            fn = getattr(self.lib, name)
            fn.argtypes, fn.restype = args, result

    def moves(self, game, color):
        actions, text = (C.c_int * 256)(), C.create_string_buffer(256 * 6)
        n = self.lib.game_moves(game, 1 if color else -1, actions, text)
        return {text.raw[6*i:6*i+6].split(b"\0")[0].decode(): actions[i] for i in range(n)}

    def tracker_moves(self, tracker):
        actions, text = (C.c_int * 256)(), C.create_string_buffer(256 * 6)
        n = self.lib.tracker_moves(tracker, actions, text)
        return {text.raw[6*i:6*i+6].split(b"\0")[0].decode(): actions[i] for i in range(n)}

    def view(self, game, color):
        text = C.create_string_buffer(65)
        self.lib.game_view(game, 1 if color else -1, text)
        return text.value.decode()

    def read(self, game):
        cells, meta = (C.c_int8 * 64)(), (C.c_int * 8)()
        self.lib.game_read(game, cells, meta)
        return list(cells), list(meta)

    def set(self, game, board, ply=0):
        pieces = [0] * 64
        for square, piece in board.piece_map().items():
            pieces[square] = piece.piece_type * (1 if piece.color else -1)
        rights = sum(1 << i for i, square in enumerate((7, 0, 63, 56)) if board.castling_rights & chess.BB_SQUARES[square])
        self.lib.game_set(game, (C.c_int8 * 64)(*pieces), 1 if board.turn else -1, rights,
                          -1 if board.ep_square is None else board.ep_square, board.halfmove_clock, ply)


class DarkchessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.native = Native()
        cls.lib = cls.native.lib

    def setUp(self):
        self.allocated = []

    def keep(self, pointer):
        self.allocated.append(pointer)
        return pointer

    def tearDown(self):
        for pointer in self.allocated:
            self.lib.bridge_free(pointer)

    def game(self, fen=None, ply=0):
        game = self.keep(self.lib.game_create())
        if fen:
            self.native.set(game, chess.Board(fen), ply)
        return game

    def play(self, game, uci, limit=1000):
        color = self.native.read(game)[1][0] == 1
        self.assertEqual(self.lib.game_step(game, self.native.moves(game, color)[uci], limit), 0)

    def test_initial_visibility_and_moves(self):
        game = self.game()
        board = chess.Board()
        for color in (True, False):
            self.assertEqual(len(self.native.moves(game, color)), 20)
            self.assertEqual(self.native.view(game, color), oracle_view(board, color))
            self.assertEqual(self.native.view(game, color).count("?"), 32)

    def test_mixed_random_opponents_are_sampled_per_game_and_keep_both_agent_rows(self):
        env = self.keep(self.lib.env_create(73, 0))
        self.lib.env_random_opponents(env, 0.1)
        random_games = 0
        for _ in range(10000):
            self.lib.env_reset(env)
            random_games += self.lib.env_has_random_opponent(env)
            self.assertEqual(self.lib.env_color(env, 0), -self.lib.env_color(env, 1))
        self.assertTrue(850 <= random_games <= 1150, random_games)
        self.lib.env_random_opponents(env, 1)
        self.lib.env_reset(env)
        for _ in range(2000):
            actions = [next(i for i in range(ACTIONS) if self.lib.env_mask(env, p)[i]) for p in (0, 1)]
            self.lib.env_step(env, *actions)
        self.assertEqual(self.lib.env_invalids(env), 0)

    def test_arena_ply_cap_does_not_draw_at_one_thousand(self):
        self.assertEqual(self.lib.encoded_ply(1000), 1)
        self.assertEqual(self.lib.encoded_ply(10000), 10)
        fen = "4k3/8/8/8/8/8/8/4K2R w - - 0 1"
        early = self.game(fen, ply=999)
        self.play(early, "h1h2", limit=10000)
        self.assertEqual(self.native.read(early)[1][3], 1000)
        self.assertEqual(self.native.read(early)[1][5], 0)
        final = self.game(fen, ply=9999)
        self.play(final, "h1h2", limit=10000)
        self.assertEqual(self.native.read(final)[1][3:7], [10000, 1, 1, 0])

    def test_learner_minibatches_exclude_frozen_opponent_rows(self):
        # Two buffers with 48 learner + 16 historical rows each (smoke run).
        rows = [self.lib.learner_row(i, 64, 48) for i in range(96)]
        self.assertEqual(rows, list(range(48)) + list(range(64, 112)))
        for start in range(0, 96, 16):
            offset = self.lib.learner_row(start, 64, 48)
            self.assertEqual(list(range(offset, offset + 16)), rows[start:start + 16])
        self.assertEqual(self.lib.learner_minibatches(2, 48, 64, 1024, 1), 6)
        self.assertEqual(self.lib.learner_minibatches(2, 384, 64, 4096, 1), 12)
        self.assertEqual(self.lib.learner_minibatches(2, 384, 64, 4096, 1.5), 18)
        self.assertEqual([self.lib.learner_row(i, 64, 64) for i in range(128)], list(range(128)))

    def test_en_passant_removes_and_reveals_victim(self):
        game = self.game()
        for move in ("e2e4", "a7a6", "e4e5", "d7d5"):
            self.play(game, move)
        self.assertEqual(self.native.view(game, True)[chess.D5], "p")
        self.play(game, "e5d6")
        cells, meta = self.native.read(game)
        self.assertEqual((cells[chess.D5], cells[chess.D6], meta[2], meta[4]), (0, 1, -1, 0))

    def test_promotion_all_pieces_both_colors(self):
        for fen, prefix, color in (("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7a8", True),
                                   ("4k3/8/8/8/8/8/p7/4K3 b - - 0 1", "a2a1", False)):
            for suffix, kind in (("n", 2), ("b", 3), ("r", 4), ("q", 5)):
                game = self.game(fen)
                self.play(game, prefix + suffix)
                cells, _ = self.native.read(game)
                self.assertEqual(cells[chess.parse_square(prefix[2:])], kind * (1 if color else -1))

    def test_castling_ignores_attacked_transit_and_loses_on_attacked_destination(self):
        game = self.game("4kr2/8/8/8/8/8/8/4K2R w K - 0 1")
        self.play(game, "e1g1")
        cells, meta = self.native.read(game)
        self.assertEqual((cells[chess.G1], cells[chess.F1], meta[1], meta[5]), (6, 4, 0, 0))
        game = self.game("4k1r1/8/8/8/8/8/8/4K2R w K - 0 1")
        self.play(game, "e1g1")
        self.assertEqual(self.native.read(game)[1][5:7], [1, -1])

    def test_leaving_king_capturable_loses_immediately(self):
        game = self.game("4k3/8/8/8/8/8/4r3/4K2R w - - 0 1")
        self.play(game, "h1h2")
        self.assertEqual(self.native.read(game)[1][5:7], [1, -1])

    def test_capture_king_and_terminal_absorbing(self):
        game = self.game("4k3/4R3/8/8/8/8/8/K7 w - - 0 1")
        self.play(game, "e7e8")
        state = self.native.read(game)
        self.assertEqual(state[1][5:7], [1, 1])
        self.lib.game_step(game, -1, 1000)
        self.assertEqual(self.native.read(game), state)

    def test_repetition_fifty_move_and_ply_limit_draws(self):
        game = self.game()
        for _ in range(2):
            for move in ("g1f3", "g8f6", "f3g1", "f6g8"):
                self.play(game, move)
        self.assertEqual(self.native.read(game)[1][5:7], [1, 0])
        game = self.game("4k3/8/8/8/8/8/8/R3K3 w - - 99 50")
        self.play(game, "a1a2")
        self.assertEqual(self.native.read(game)[1][5:7], [1, 0])
        game = self.game(chess.STARTING_FEN, ply=999)
        self.play(game, "e2e4")
        self.assertEqual(self.native.read(game)[1][5:7], [1, 0])

    def test_irrelevant_en_passant_does_not_change_repetition_key(self):
        game = self.game()
        self.play(game, "e2e4")
        with_ep = C.create_string_buffer(35)
        self.lib.game_key(game, with_ep)
        board = chess.Board()
        board.push_uci("e2e4")
        board.ep_square = None
        self.native.set(game, board, 1)
        without_ep = C.create_string_buffer(35)
        self.lib.game_key(game, without_ep)
        self.assertEqual(with_ep.raw, without_ep.raw)

    def test_hidden_piece_identity_cannot_leak(self):
        game = self.game()
        view, moves = self.native.view(game, True), self.native.moves(game, True)
        board = chess.Board()
        board.set_piece_at(chess.D8, chess.Piece(chess.KNIGHT, chess.BLACK))
        self.native.set(game, board)
        self.assertEqual(self.native.view(game, True), view)
        self.assertEqual(self.native.moves(game, True), moves)

    def test_invalid_game_action_does_not_mutate(self):
        game = self.game()
        before = self.native.read(game)
        for action in (-1, NOOP, 999999):
            self.assertEqual(self.lib.game_step(game, action, 1000), -1)
            self.assertEqual(self.native.read(game), before)

    def test_power_law_entropy_schedule(self):
        for alpha in (0, 0.25, 0.5, 1, 1.5):
            values = [self.lib.scheduled_beta(0.02, alpha, e) for e in (0, 1, 9, 99, 999)]
            for epoch, value in zip((0, 1, 9, 99, 999), values):
                self.assertAlmostEqual(value, 0.02 / (1 + epoch)**alpha, delta=1e-8)
            self.assertEqual(values, sorted(values, reverse=True))

    def test_observation_has_board_and_three_context_values(self):
        env = self.keep(self.lib.env_create(8, 0))
        for player in (0, 1):
            obs = list(self.lib.env_observation(env, player)[:OBS_SIZE])
            self.assertEqual(len(obs), 899)
            for square in range(64):
                self.assertEqual(sum(obs[14*square:14*(square+1)]), 1)
            self.assertEqual(obs[896:], [0, float(self.lib.env_color(env, player) == 1), 1])

    def test_turn_masks_zero_sum_terminal_and_same_step_reset(self):
        env = self.keep(self.lib.env_create(11, 0))
        colors = [self.lib.env_color(env, p) for p in (0, 1)]
        for player, color in enumerate(colors):
            mask = list(self.lib.env_mask(env, player)[:ACTIONS])
            self.assertEqual(sum(mask), 20 if color == 1 else 1)
            self.assertEqual(mask[NOOP], color == -1)
        # An invalid acting player's move must forfeit, with rewards tied to
        # the old colors even though the returned observations are a new game.
        self.lib.env_step(env, float("nan"), float("nan"))
        for p in (0, 1):
            self.assertEqual(self.lib.env_reward(env, p), -colors[p])
            self.assertEqual(self.lib.env_terminal(env, p), 1)
        self.assertEqual(self.lib.env_ply(env), 0)
        self.assertEqual(self.lib.env_invalids(env), 1)

    def test_scripted_bot_rollouts_have_no_illegal_moves(self):
        env = self.keep(self.lib.env_create(77, 1))
        rng = random.Random(123)
        for _ in range(1200):
            legal = [i for i in range(ACTIONS) if self.lib.env_mask(env, 0)[i]]
            self.lib.env_step(env, rng.choice(legal), NOOP)
        self.assertEqual(self.lib.env_invalids(env), 0)

    def test_random_games_against_python_chess_and_observation_only_tracker(self):
        rng = random.Random(918)
        total_plies = 0
        for episode in range(120):
            game = self.lib.game_create()
            trackers = {color: self.lib.tracker_create(1 if color else -1) for color in (True, False)}
            board = chess.Board()
            counts = {oracle_key(board): 1}
            try:
                for ply in range(300):
                    actual = self.native.moves(game, board.turn)
                    expected = {move.uci() for move in oracle_moves(board)}
                    self.assertEqual(set(actual), expected, board.fen())
                    self.assertEqual(len(set(actual.values())), len(actual))
                    for color in (True, False):
                        view = self.native.view(game, color)
                        self.assertEqual(view, oracle_view(board, color), board.fen())
                        self.assertEqual(self.lib.tracker_observe(trackers[color], view.encode()), 0, board.fen())
                    self.assertEqual(self.native.tracker_moves(trackers[board.turn]), actual, board.fen())
                    options = sorted(expected)
                    # Mix unconstrained and king-preserving play to cover long
                    # histories and special moves as well as immediate losses.
                    if episode % 2:
                        safe = []
                        for uci in options:
                            after = board.copy(stack=False)
                            after.push(chess.Move.from_uci(uci))
                            if not any(m.to_square == after.king(not after.turn) for m in oracle_moves(after)):
                                safe.append(uci)
                        options = safe or options
                    uci = rng.choice(options)
                    self.lib.tracker_record(trackers[board.turn], actual[uci])
                    self.assertEqual(self.lib.game_step(game, actual[uci], 1000), 0)
                    previous = board.turn
                    board.push(chess.Move.from_uci(uci))
                    key = oracle_key(board)
                    counts[key] = counts.get(key, 0) + 1
                    legal = oracle_moves(board)
                    lost = board.king(previous) is None or any(m.to_square == board.king(previous) for m in legal)
                    won = board.king(board.turn) is None or not legal
                    draw = counts[key] >= 3 or board.halfmove_clock >= 100 or ply + 1 >= 1000
                    winner = (1 if board.turn else -1) if lost else (0 if draw else ((1 if previous else -1) if won else 0))
                    cells, meta = self.native.read(game)
                    for square in range(64):
                        piece = board.piece_at(square)
                        self.assertEqual(cells[square], 0 if piece is None else piece.piece_type * (1 if piece.color else -1))
                    self.assertEqual(meta[2], -1 if board.ep_square is None else board.ep_square)
                    self.assertEqual(meta[4:7], [board.halfmove_clock, int(lost or won or draw), winner], board.fen())
                    total_plies += 1
                    if meta[5]:
                        break
            finally:
                self.lib.bridge_free(game)
                for tracker in trackers.values():
                    self.lib.bridge_free(tracker)
        self.assertGreater(total_plies, 2000)
        print(f"\nDifferential oracle: {total_plies} plies across 120 games")


class SubmissionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        subprocess.run(["bash", "scripts/build_darkchess.sh", "cpu"], cwd=ROOT, check=True, capture_output=True)
        spec = importlib.util.spec_from_file_location("submission", ROOT / "scripts/submit_darkchess.py")
        cls.submit = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.submit)
        cls.native = Native()

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.weights = self.root / "weights.bin"
        self.weights.write_bytes(bytes((8 * OBS_SIZE + (ACTIONS + 1) * 8 + 3 * 8 * 8) * 4))
        self.config = self.root / "run.ini"
        self.config.write_text("[base]\nenv_name=darkchess\nobservation_size=899\n[policy]\nhidden_size=8\nnum_layers=1\n")

    def command(self, *extra):
        return [str(ROOT / "build/darkchess_bot_static"), str(self.weights), "8", "1", "0.001", "1", "73", "2", *extra]

    def test_policy_validation_rejects_truncated_and_nonfinite_weights(self):
        subprocess.run(self.command("--check"), check=True, capture_output=True)
        self.weights.write_bytes(self.weights.read_bytes()[:-4])
        self.assertNotEqual(subprocess.run(self.command("--check"), capture_output=True).returncode, 0)
        self.weights.write_bytes(self.weights.read_bytes() + array.array("f", [float("nan")]).tobytes())
        self.assertNotEqual(subprocess.run(self.command("--check"), capture_output=True).returncode, 0)

    def test_package_rejects_fractional_model_dimensions(self):
        self.config.write_text("[base]\nenv_name=darkchess\n[policy]\nhidden_size=8.5\nnum_layers=1\n")
        with self.assertRaisesRegex(ValueError, "finite integers"):
            self.submit.package(self.weights, self.config, self.root / "bad.zip")

    def test_archive_allowlist_permissions_and_protocol(self):
        archive = self.root / "bot.zip"
        manifest = self.submit.package(self.weights, self.config, archive)
        self.assertEqual(manifest["action_count"], ACTIONS)
        with zipfile.ZipFile(archive) as bundle:
            names = bundle.namelist()
            self.assertIn("run.sh", names)
            self.assertIn("bot", names)
            self.assertNotIn(".fow-token", names)
            self.assertEqual(len(names), 9)
            for name in ("run.sh", "bot"):
                self.assertEqual(bundle.getinfo(name).external_attr >> 16 & 0o111, 0o111)
            bundle.extractall(self.root / "unpacked")
        for name in ("run.sh", "bot"):
            (self.root / "unpacked" / name).chmod(0o755)
        view = oracle_view(chess.Board(), True)
        result = subprocess.run([str(self.root / "unpacked/run.sh")],
                                input=f"fow\nw 180 2\n{view}\n180\n", text=True, capture_output=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        ready, move = result.stdout.splitlines()
        self.assertEqual(ready, "ready")
        self.assertIn(move.removeprefix("move "), {m.uci() for m in oracle_moves(chess.Board())})

    def test_real_protocol_games_both_colors(self):
        rng = random.Random(719)
        for color in (True, False):
            for _ in range(3):
                proc = subprocess.Popen(self.command(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE, text=True, bufsize=1)
                game = self.native.lib.game_create()
                selector = selectors.DefaultSelector()
                selector.register(proc.stdout, selectors.EVENT_READ)
                def send(text):
                    proc.stdin.write(text + "\n")
                    proc.stdin.flush()
                def receive():
                    self.assertTrue(selector.select(5), "Bot did not respond")
                    return proc.stdout.readline().strip()
                try:
                    send("fow")
                    send(("w" if color else "b") + " 180 2")
                    self.assertEqual(receive(), "ready")
                    for ply in range(300):
                        turn = ply % 2 == 0
                        send(self.native.view(game, color))
                        legal = self.native.moves(game, turn)
                        if turn == color:
                            send("180")
                            line = receive()
                            self.assertTrue(line.startswith("move "), line)
                            uci = line[5:]
                            self.assertIn(uci, legal)
                        else:
                            uci = rng.choice(sorted(legal))
                        self.assertEqual(self.native.lib.game_step(game, legal[uci], 1000), 0)
                        if self.native.read(game)[1][5]:
                            break
                    proc.stdin.close()
                    self.assertEqual(proc.wait(timeout=10), 0, proc.stderr.read())
                finally:
                    selector.close()
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait()
                    for stream in (proc.stdin, proc.stdout, proc.stderr):
                        stream.close()
                    self.native.lib.bridge_free(game)

    def test_duplicate_or_premature_clock_fails(self):
        view = oracle_view(chess.Board(), True)
        for stream in ("fow\nw 180 2\n180\n", f"fow\nw 180 2\n{view}\n180\n180\n"):
            result = subprocess.run(self.command(), input=stream, text=True, capture_output=True, timeout=10)
            self.assertNotEqual(result.returncode, 0)


if __name__ == "__main__":
    unittest.main()
