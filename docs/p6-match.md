# Gravel Road P6 versus current reconstruction

The completed, isolated CPU-only trial used immutable copies of reconstruction
at **23,423,090,688 learner steps** and GitHub's frozen P6 checkpoint. Fifty
shuffled seeds were played with both colors, for **100 completed games**.

| Reconstruction result | Wins | Draws | Losses |
| --- | ---: | ---: | ---: |
| White | 26 | 1 | 23 |
| Black | 32 | 1 | 17 |
| Total | **58** | **2** | **40** |

The win rate was **58%**, or **59% of available points** when draws count half.
This is a modest lead in this matchup, not an overall rating. It supersedes the
smaller pilot, which had correlated opening seeds. No games failed.

The 100-game run took **6.13 minutes** on two physical CPU cores. P6's two active
decisions took an average of **0.060 seconds** per own move; both active and
inactive P6 inference together took **341.8 seconds**. No GPU was used. GitHub,
the live training pool, and the playable site were not changed by this match.

This checkpoint predates the approved learning-rate reduction from 0.0009 to
0.0003, so the match provides a benchmark for assessing that change later.

## Models and rules

- Reconstruction SHA-256:
  `c7fbefc1f5ce8b8f7383dc97a22ca4db95fb03b67c57577262481cce9cd3a0da`.
- P6 SHA-256:
  `921a5fdd9c172bcc6aabb686fc72e0f60048351c08a9e7142302d9d87a592033`.
- P6 checkpoint branch/commit: `darkchess/p6-checkpoint`,
  `86c469078e6bcb45889c06d66e9a65e4e31de97b`.
- Matching P6 architecture and observation source: `darkchess/step-based-entropy`,
  `e75b190294840a4bc20beff80158d6e5f5d89929`.

P6 uses a native CPU version of the FP32 architecture-1 port verified for the
separate browser play site. Four consecutive real-checkpoint logit vectors
matched the JavaScript port exactly; 1,441 encoder fixtures also matched. The
native backend reduced measured per-forward latency from about 0.18 seconds to
0.030 seconds without changing the parameters or network operations. That port matched 1,441 native board/mask/observation fixtures, including
the 97-action pick/place decoder and the 996-feature Fourier observation. Four
successive real-checkpoint predictions matched an independent NumPy reference
within `1.32e-5` maximum logit error. FP32 CPU arithmetic is not promised to be
bit-for-bit identical to the original BF16 GPU rollout implementation.

Both models use stochastic masked sampling and receive only their own fogged
observations and legal-action information. The native C referee adjudicates
immediate king-exposure loss, captures, threefold repetition, the 50-move rule,
and the 10,000-ply cap. There are no Stockfish calls in this match.

The models have different native decision clocks. Reconstruction advances its
RNN once per ply, including inactive turns. P6 advances twice per ply, for pick
and place, including both inactive decisions. The opponent's selected square
remains hidden on those inactive decisions. Both states reset between games.
The worker checks consecutive ply numbers and recurrent-advance counts. All
100 saved move traces, totaling 5,708 plies, were replayed against the native
referee. Their outcomes, model hashes, 50 distinct paired seeds, and complete
recurrent clocks were verified.

## Reproduce

Compile the inherited CPU bridge, without a GPU:

```sh
mkdir -p build
gcc -std=c11 -O3 -shared -fPIC -D_POSIX_C_SOURCE=200809L -I. -Isrc \
  scripts/misty_native_bridge.c -lm -lpthread -o build/misty_bridge.so
gcc -std=c11 -O3 -ffp-contract=off -shared -fPIC \
  scripts/p6_native_policy.c -lm -o build/p6_runtime.so
```

Use Node 22 at the workspace's existing `.deps/node/bin/node`, and Python with
the existing `python-chess` dependency. Download the original P6 LFS checkpoint,
verify its hash, and run:

```sh
python scripts/evaluate_p6_match.py \
  --weights /absolute/path/to/reconstruction.bin \
  --p6-weights /absolute/path/to/p6.bin \
  --bot-id your-reconstruction-checkpoint \
  --output logs/p6-match --games 100 --seconds 1800 --p6-backend native
python scripts/verify_p6_match.py logs/p6-match --games 100
```

Results, complete games, per-ply inference timing, immutable inputs, and the
native replay checks are retained in `logs/p6-vs-reconstruction-100-20261021`.
The native/JavaScript compatibility check is recorded in
`logs/p6-inputs/native-backend-verification.json`.

The earlier 16-game pilot and interrupted extension used neighboring raw LCG
seeds, which correlated opening choices. They are excluded from the final result.
The final run hashes each pair's base seed before initializing either policy,
shares that seed across its two colors, and uses 50 distinct paired seeds. This
also makes the final run reproducible for a future checkpoint comparison.
