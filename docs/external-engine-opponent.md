# Cheap fixed engine opponent

## Reconstruction versus Misty strength trial, 2026-10-16

Frozen reconstruction `b0387` (7,795,113,984 worker steps) played 32 games
against Rust Misty v1.6, paired across 16 seeds with one game per color.
Reconstruction scored 1 win, 0 draws and 31 losses (3.125% wins): 0/16 wins
as White and 1/16 as Black. All games completed with legal native actions;
there were no adapter errors or belief-cap hits. Every loss ended on the
reconstruction move that left its king capturable under the native referee.

Both players received fog-only observations. Reconstruction used stochastic
masked CPU inference and advanced its shared RNN on every ply. Misty's search
target was 0.1 seconds, with a 100,000-world belief cap and the existing
Stockfish 8 depth-1 leaf engine. Its actual mean / p95 decision time was
0.476 / 2.091 seconds over 664 decisions. The trial took 324.7 seconds on
two otherwise spare physical CPU cores and did not use the training GPU.
The native immediate king-exposure rule is retained; Misty's search assumes
king capture, so this is a benchmark of the adapted configuration.

A separate 16-game CPU sanity check of the same reconstruction snapshot won
all games against the final paused baseline, with eight games per color.
This supports the CPU inference path functioning, rather than establishing
a calibrated playing rating. Raw games, pinned inputs, CPU control and summary
are in `logs/misty_strength_b0387_20261016_01s/`. Run future trials with
`scripts/evaluate_misty_match.py`; incomplete color pairs and failed requests
are reported separately and excluded from balanced win rates. Live PPO,
pretraining and the production opponent pool were unchanged by this trial.

## Isolated Misty benchmark, 2026-10-16

Branch `codex/misty-opponent-benchmark` adds a fog-only IPC opponent, a separate
Rust-accelerated Misty worker, compatibility checks, an independent collector,
and an exporter compatible with the existing recurrent imitation trainer.
Reproduce with `scripts/build_misty_experiment.sh`, then
`scripts/run_misty_benchmarks.py --help`. No production pool was changed by this experiment.
Raw results and input hashes are in `logs/misty_benchmark_20261016/summary.json`.

Misty commit `5ba2c31e52868ba79e34e3eb2e042e14847ab4a9`, profile v1.6,
Rust beliefs and Rust search enabled, one CPU thread, belief cap 100,000.
The existing Stockfish 8 depth-1 leaf engine was used. No sampled decision hit
the belief cap. Tests covered 2,008 positions / 4,016 perspectives: visibility,
legal masks and observation encoding matched. Terminal rules differ: Misty
search assumes king capture; our native referee retains immediate king-exposure
losses. The adapter does not make its search rules identical.

Measured synchronous end-to-end move latency (32 decisions per budget), with
only one of 1,024 game lanes using Misty:

| Search budget | Mean / p95 move seconds | PPO environment steps/s | CPU use |
| --- | --- | --- | --- |
| 0.1 s | 0.287 / 1.417 | 5,088 | 200% |
| 0.5 s | 1.102 / 5.724 | 1,685 | 217% |
| 1 s | 1.830 / 7.343 | 1,054 | 197% |
| 5 s | 5.997 / 15.236 | 334 | 197% |

CPU percentages count all owned processes, relative to one logical CPU.
Budgets are not hard end-to-end limits. Frozen controls reached about 18,155
environment steps/s. Current Stockfish sparring (15% games, 40% engine advice)
reached 15,880, with mean / p95 opponent callback 0.107 / 0.268 ms. Pure shallow
Stockfish reached 6,031, with 0.220 / 0.299 ms callbacks. Frozen GPU inference
amortized 5.8 microseconds per move at batch 512 (separate FP32 reference);
PPO throughput was measured with the actual BF16 trainer.

Independent Misty collectors left ordinary PPO at 19,896–20,502 steps/s versus
20,477 for matched controls, a measured 0–2.8% change. PPO completed updates
while requests were outstanding. This demonstrates nonblocking offline data
collection, not asynchronous PPO ingestion. Only 4–17 teacher moves were
collected per short concurrent trial, so stronger latency or strength claims
would require longer games.

The offline pilot exported 172 labels in 15 whole-game sequences, with 135
training and 37 validation labels. Recurrent observations include intervening
opponent plies. Private board targets are recorded by the native collector,
never sent to Misty or the policy. The existing student successfully ran a
supervised forward/backward pass, including reconstruction gradients through
the shared recurrent layers. No live weights were updated by the pilot.

Bulk synchronous Misty is too expensive. Batched frozen bots are cheapest;
shallow Stockfish is the practical stronger live opponent. A low-budget,
independent Misty collector is feasible for limited offline experiments.

The optional `bot_policy=3` opponent mixes a persistent CPU Stockfish 8 engine
with the existing fog-only tactical bot. Stockfish may see the complete board;
the recurrent learner still receives exactly its native fog observations.
The native referee, action encoding and observation construction are unchanged.
Engine replies are checked against native moves; an engine error or unsupported
standard terminal falls back to the tactical bot and increments diagnostics.
One UCI process is reused per environment thread. Linux/POSIX builds are needed.

The live curriculum uses this opponent in 15% of episode starts. Stockfish initially advises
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
history and exploration schedule. Native PPO starts its optimizer afresh on
these infrastructure restarts. The third learner adopts it after pretraining.

The shared engine curriculum is separate from neural promotions. At the existing
neural evaluation cadence, each PPO learner plays 128 paired-color probe games.
At least 90% wins triggers 512 independent confirmation games; at least 90%
wins there qualifies the learner. Draws do not count as wins. Incomplete,
unbalanced, invalid-action or engine-error results cannot qualify. Any learner
can advance the shared opponent's Stockfish advice probability by ten percentage
points up to 60%. Search depth and node budget stay fixed.
Concurrent successes against the same level advance it once. The 15% sparring
share stays fixed, and the neural pool and its promotion gate are unchanged.

The controller atomically publishes a tiny settings file; each environment thread
checks it at most once per second. Each game adopts its difficulty and sampling
share on reset, never in the middle of a game. Difficulty increases do not
restart trainers, reset recurrent memory, or discard optimizer state. Optional
engine evaluation failures are recorded without stopping PPO. Reports and
curriculum history survive restarts. At 60% advice, another confirmed qualification starts the next cycle.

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

## Overnight baseline refresh cycles

When any PPO learner confirms at least 90% wins against 60% Stockfish advice,
the shared controller copies the latest completed baseline checkpoint into an
immutable, hashed `engine_foundations/cycleNNNN.bin`. Its policy replaces the
handcrafted fallback, advice returns to 10%, and Stockfish Skill Level increases
by two (0 to 2 initially). Each following qualification raises advice by ten
percentage points up to 60%; another success there repeats the cycle with the
latest saved baseline. Skill Level tops out at 20, where the curriculum holds
rather than silently claiming a further increase. Depth 1, requested nodes 64,
Hash 1 MB and Threads 1 remain unchanged. Skill changes reduce the engine's
intentional move-selection handicap, rather than adding search work.

The first cycle switches at saved checkpoints to a ten-policy layout: the same
eight frozen neural pool members plus one frozen sparring baseline. This one-time
infrastructure restart preserves model/head, steps and exploration schedule but
starts a fresh native optimizer. Later cycles hot-load their foundation at existing
checkpoints, with optimizer state preserved. A changed frozen policy resets games
and recurrent states at that safe boundary, as existing pool updates already do.

To avoid an extra full network forward, about 15% of parallel game lanes use the
frozen baseline, replacing the historical-policy inference already performed for
those lanes. The other 85% retain the eight-bot relative sampling distribution.
This makes 15% a share of game lanes/training transitions; completed-game fractions
can differ with game length and remain logged. The baseline receives only its fog
observations on every ply, even when Stockfish overrides its proposed move. Its
recurrent memory therefore remains consistent. No privileged board enters either
neural policy. The learner trains on its resulting games as normal.

A 256-game paired-colour pilot at 60% advice took 0.196 versus 0.193 ms per engine
call for skill 0 versus 2 with tactical fallback; with neural fallback it took
0.198 versus 0.193 ms. The baseline won 52.3% versus 47.3% in the tactical pair,
and 40.2% versus 34.4% in the neural pair. These small stochastic pilots suggest
an incremental challenge, not a calibrated Elo gain. All four had zero engine
errors and zero invalid actions. See `logs/overnight_cycle_20261015/`.
