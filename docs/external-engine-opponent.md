# Cheap fixed engine opponent

Current reconstruction-only configuration (2026-10-18): baseline PPO is paused,
while the independent fresh-data reconstruction pretrainer continues. Recurrent
PPO uses 60% frozen-pool lanes, 30% mixed Stockfish/frozen-reconstruction lanes
(40% Stockfish moves at the current mixed difficulty), and 10% lanes where the
opponent's first N turns use Stockfish, then the
same frozen reconstruction bot takes over. With 1,024 games, rounding gives
614 / 308 / 102 lanes. N follows the adaptive ladder below (currently 15).
The eight neural opponents and their relative weights
remain intact, including archived baseline and branching bots. Both engine
variants share one extra GPU policy slot; its frozen RNN observes every ply.
The shared controller refreshes that slot on each reconstruction promotion.
The active reconstruction learner uses constant exploration coefficient 0.001,
learning rate 0.0009 and board-loss lambda 0.1. The launch wrapper applies the
saved per-worker exploration setting even when an older manager supplies
power-law arguments, and records the effective setting in its runtime metadata.

The opening opponent also has its own adaptive ladder: 5, 7, 9, ... Stockfish
turns. Each increase requires at least 90% actual wins in a 128-game probe and
an independent 512-game confirmation, both balanced by color against the same
frozen fallback and exact prefix length. Mixed-partner or neural-pool wins do
not qualify it. Stale confirmations cannot advance a newer prefix or opponent.
The six-field curriculum file hot-loads the new length on new games; ordinary
mixed lanes retain their probabilistic advice. After the initial native upgrade,
length changes preserve the running PPO optimizer and recurrent sequences.

An optional bounded per-thread cache stores four shallow-engine samples for
each exact FEN, with skill, node budget and depth included in the key. Native
legality is checked again on hits. It is enabled only for PPO; pretraining and
independent evaluation use fresh engine calls. This bounds storage to about
1.3 MB per environment thread and retains some skill-level move variation.

Six-update, identical-checkpoint trials in the existing allocation measured
50.1–51.0k environment plies/s for frozen-only PPO, 35.3k for 20% mixed-engine
PPO, and 38.3k for 80/10/10 (including auxiliary reconstruction training).
The latter had 58.5% engine-cache hits and zero invalid moves or engine errors.
Without caching it measured 33.8k. These short trials are throughput checks,
not evidence of improved playing strength. Logs and commands are in
`logs/reconstruction_80_10_10_cached_20261016/results.json`.

The training wrapper enforces `ppo_enabled_workers` before starting CUDA, even
for an older manager finishing pretraining. Completed offline artifacts stay
held separately when their PPO slot is disabled. A controlled infrastructure
restart preserves network/head, saved step counts and entropy phase, but
restarts the native PPO optimizer. Later frozen-opponent refreshes hot-load
without restarting the optimizer. The original 90% neural promotion gate stays
in place; periodic color-balanced pure-Stockfish probes track the short-term
goal separately. Misty is excluded from the live rollout loop based on the
separate Misty benchmark.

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
