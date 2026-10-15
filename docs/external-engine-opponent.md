# Cheap fixed engine opponent

The optional `bot_policy=3` opponent mixes a persistent CPU Stockfish 8 engine
with the existing fog-only tactical bot. Stockfish may see the complete board;
the recurrent learner still receives exactly its native fog observations.
The native referee, action encoding and observation construction are unchanged.
Engine replies are checked against native moves; an engine error or unsupported
standard terminal falls back to the tactical bot and increments diagnostics.
One UCI process is reused per environment thread. Linux/POSIX builds are needed.

The live curriculum uses this opponent in 5% of episode starts. Stockfish advises
10% of its moves at skill 0, depth 1, at most 64 requested search nodes; the other
moves use the tactical bot. There is no uniform-random opponent. The eight neural
opponents keep their existing relative sampling weights. Promotion remains 90%
against each of those eight: the fixed full-board sparring opponent is reported
separately rather than being added to the promotion gate.

The launch wrapper reads pinned engine and native trainer paths from the shared
registry's `engine_opponent` object, verifies their SHA-256 values and passes
all existing training arguments through. Its only overrides select the scripted
opponent, its episode share and its advice probability. A worker can adopt this
wrapper at a saved checkpoint, preserving model, reconstruction head, PPO step
history and exploration schedule. The third learner adopts it after pretraining.

The native metrics include learner win rate against this opponent, the actual
engine episode fraction, milliseconds per UCI move, protocol errors and native
fallbacks at standard terminal positions. Keeping all inference local avoids
online services and GPU use for the opponent.

## Pilot results

Using one frozen baseline checkpoint, pure lowest-skill depth-1 Stockfish won
all 128 games, so it was too difficult. With advice on 10% of moves, the baseline
won 91 of 256 paired-seed, color-balanced games (35.5%): 48/128 as white and
43/128 as black. There were 317 engine calls and no errors. This is a Dark Chess
pilot win rate, not a chess Elo estimate.

Two otherwise identical 1,048,576-step trials took 29.00 seconds without the
opponent and 29.35 seconds with the 5% curriculum. Short-run logged throughput
was approximately 4% lower in the curriculum trial on the shared GPU; the wall
time difference was approximately 1%. Measured engine episode fraction was
5.33%, engine calls took 0.28 ms on average and no protocol errors occurred.
Artifacts and exact trial commands are in `logs/stockfish_pilot/`.

## Reproduce the engine build

Download the official source archive:
`https://codeload.github.com/official-stockfish/Stockfish/tar.gz/refs/tags/sf_8`.
Verify SHA-256
`e2b77d801d8837c22c2391b8cae08622c1434a2bb5947ddb08b081e1ad35c76c`,
extract it and run `make -j2 build ARCH=x86-64-modern` in its `src` directory.
No neural weights are required. Keep the release source and `Copying.txt`
(GPLv3) alongside the installed engine. Use `DARKCHESS_ENGINE` to select it;
`DARKCHESS_ENGINE_NODES`, `DARKCHESS_ENGINE_DEPTH` and
`DARKCHESS_ENGINE_SKILL` configure native sparring strength.

`scripts/build_darkchess.sh cuda` builds the optional engine-capable trainer.
Tests cover UCI protocol, FEN, legal move conversion, unchanged fog observations,
missing-engine detection and preservation of training arguments. The standalone
benchmark supports paired seeds and separate white/black results.
