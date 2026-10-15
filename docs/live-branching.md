# Live trajectory branching experiment

This experiment lives on `codex/live-branching`. The original league and its
checkpoints are preserved. Branching is off by default. The native `.bin` format
is unchanged. Existing checkpoints save weights only, so the experiments start
fresh optimizers; they cannot restore unavailable optimizer state.

## Architecture and correctness

Dark Chess uses CPU environments with CUDA inference and PPO. The policy is a
linear encoder, four 512-wide MinGRU layers, and action/value decoders. Both
players have recurrent carry, including frozen policies. Policy rows are grouped
by opponent, so physical row addresses must be resolved separately for each
player. There was no arbitrary game-plus-RNN restart facility.

In legacy mode, at an eligible pre-observation boundary the collector saves a value copy of the
complete `DCGame` (board, turn, castling, en passant, clocks, repetition history),
both colors and policy identities/versions, scripted opponent mode/RNG, and both
players' actual pre-observation recurrent memories. Layer-strided CUDA copies
keep those memories on the GPU. Fogged observations and masks are regenerated
from the copied game. The true board never becomes a policy input. Debug mode
checks both players' observation hashes and actual CUDA memories.

The original game continues. Children keep their own action-sampling streams;
scripted opponent RNGs are split independently. No opening observations are
replayed. A snapshot has at most three children by default, and those children
cannot branch again (`max_depth=1`). The default captures at most one point per
stage per root history; `max_captures_per_stage` allows more. An optional
`max_captures_per_game` bounds the combined middle/end count (zero disables that
additional bound). Unused expired snapshots release quota; consumed snapshots
continue to count against that original game's quota. Queues are partitioned by opponent, learner color and side to
move. Used storage remains immutable until PPO completes.

Snapshots expire at every PPO update. Capture and consumption happen within the
same synchronous rollout collection phase, with matching learner and frozen
opponent versions. As in baseline recurrent PPO, a live episode's carry may
span updates; the clone matches the actor's actual current carry, rather than
claiming to reconstruct its history under newly updated weights.
Branching explicitly rejects asynchronous collection,
per-horizon carry resets, GPU game environments, and a separate neural teacher.
These restrictions avoid silently cloning inconsistent memory. Ordinary PPO
can still use the existing asynchronous infrastructure when branching is off.

A child begins only when a collector environment needs a new episode. Incoming
terminal/reward values still close the preceding episode for GAE. A separate
actor reset mask prevents the restored RNN from being zeroed at this boundary.
Rollouts record restore IDs; recurrent sequence training injects the same saved
pre-observation memory at every interior branch boundary and cuts gradients
across that boundary. Shared network parameters receive gradients from all new
transitions. Snapshot memories are detached, as are ordinary truncated-sequence
initial carries. Values, log probabilities, masks, terminal flags and the
existing horizon bootstrap retain their normal alignment. The opening contributes
data only through its original trajectory.

## Sampling and limitations

### Distinct learner setup moves

`branching.distinct_first_moves=1` enables the revised continuation experiment.
Only positions where the learner is to move can be captured. The original
trajectory's sampled move is already tried; each child takes a different
remaining legal action in descending policy-probability order (at most
`max_continuations`, or the number of alternatives available). The stage filters
are unchanged.

Capture stores both players' actual recurrent carries after they observe the
snapshot, reusing the ordinary inference pass. Children restore those carries
and apply their selected learner move directly to a private game copy. Both
fogged observations and masks are regenerated from the resulting board. The
first PPO observation is therefore one ply after the snapshot, with the frozen
opponent to move. The setup move has no PPO action/log-probability/value/target
row, reward, return contribution or agent-step count. Incoming rewards and
terminal flags still close the preceding collected game. Recurrent sequence
replay injects the same detached post-observation carry at the branch boundary;
the setup computation has no backward path.

If a setup move ends the game, its child is discarded and its result is logged
only in `branch/setup_terminal`; it never counts as a training win. The original
game and frozen opponent behavior are preserved. `branch/setup_moves`,
`branch/setup_action_probability`, `branch/setup_seconds`,
`branch/setup_training_transitions` (zero), and `branch/distinct_first_moves`
make the setup cost and exclusion visible. In this mode
`branch/first_action_divergence` describes the setup move and is one by
construction; it is not evidence of better learning.

The default remains zero for reproducing legacy experiments. Current shared
training enables the option only for its branching worker and records the
change boundary; earlier branching history used ordinary policy sampling.

`[branching]` in `config/default.ini` contains all parameters. The requested
episode start fractions are 40% initial / 40% middle / 20% end. Middle positions
require at least 16 plies and at most 30 pieces; end positions require at least
40 plies and at most 12 pieces. Both kings, nonking material for both sides,
multiple legal choices and remaining draw-clock/ply budget are required.
Empty queues try the other intermediate stage, then the initial position.
Requested fractions, actual fractions and fallbacks are all logged.

The current shared branching worker overrides the defaults: 20% fresh / 80%
snapshot requests (middle/end in a 2:1 ratio), capture probability 1, and five
snapshots per original game across both stages, each with up to three children.
These are different saved positions, not extra repetitions of one action.
The worker now uses `capture_interval_min=2`, `capture_interval_max=4`: its first
capture is chosen uniformly among the first four eligible learner turns, then
each following capture is scheduled 2--4 eligible learner turns later. At fixed
eligibility this spreads five opportunities over an average 12 learner-turn
intervals rather than the greedy four. Turns that fail the existing stage,
material, legal-choice or learner-to-move filters do not advance this clock.
The clock persists across PPO updates; expired unused points release quota but
do not reset the sampling schedule. Each new original game gets a new schedule.
The default 1/1 intervals reproduce the greedy sampler without extra RNG draws.

This is online random spacing, not a uniform sample of the unknown eventual
game length. Long games can still exhaust five captures before ending, while
short games may supply fewer than five. It needs no completed-game wait, opening
replay, extra network pass or increased cache. Capture probability additionally
thins scheduled opportunities; cache-full opportunities are skipped, rather
than bunched into the next available turn. `branch/capture_mean_ply`, capture-ply
bins, `capture_mean_eligible_gap` and `capture_adjacent_fraction` expose the
resulting spread. At each PPO update all
cached positions expire, so the configured request split is not a guarantee of
the measured episode-start split. The dashboard displays both separately.

In the initial profile endgames are scarce. Actual starts are approximately
47% initial / 52% middle / 1% end. This is not a successful realization of the
requested 20% endgame fraction; current games often finish before that stage.
Queues are bounded and a full queue never overwrites PPO's saved memories.

The sampler balances learner color episode and transition exposure, within a
configurable episode tolerance. It does not mirror boards, swap memories,
change rules, or change rewards. The separate public visible-threat filter used
in the reported experiment applies equally to both players. Baseline and
branching use exactly the same filter setting. Those guarded-profile scores
should not be mixed with earlier unguarded league scores.

The optional entropy strategy weights eligible snapshots by normalized learner
action entropy squared plus 0.001, mixed with 25% uniform choices. Entropy uses
only learner logits and observation-valid masks. A singleton action set, including
the inactive player's NOOP observation, has entropy zero. High entropy is a
sampling heuristic, not a claim of strategic importance. Random selection is
the default; no full entropy learning trial was run.

## Reproduce and monitor

Run from `/orcd/home/002/jumeng/gravel-road/experiments/live-branching` on an
allocated GPU. Use the repository's `.venv/bin/python`, not system Python 3.6.

```bash
module load cuda/12.9.1
export NCCL_HOME=/orcd/home/002/jumeng/gravel-road/.deps/nccl/nvidia/nccl
NVCC_ARCH=sm_89 bash scripts/build_darkchess.sh cuda
/orcd/home/002/jumeng/gravel-road/.venv/bin/python -m pip install -r requirements-branching.txt

/orcd/home/002/jumeng/gravel-road/.venv/bin/python scripts/run_darkchess_branching.py prepare \
  --folder logs/branching_next \
  --source-protocol ../board-reconstruction/logs/reconstruction_lambda_pilot_20261014/protocol.json \
  --weights ../color-balance/logs/visible_safety_continuation_20261014/checkpoints/darkchess/visible_safety_balanced/0000000100663296.bin \
  --steps 12582912 --eval-every 4194304 --games 512 --seeds 73 137 --seconds 900

/orcd/home/002/jumeng/gravel-road/.venv/bin/python scripts/run_darkchess_branching.py run \
  --folder logs/branching_next --methods baseline random

cat logs/branching_next/status.json
tail -f logs/branching_next/random_seed_73/trainer.out
/orcd/home/002/jumeng/gravel-road/.venv/bin/tensorboard \
  --logdir logs/branching_next/tensorboard --host 127.0.0.1 --port 6006
```

`prepare` snapshots the weights, opponents and executables, records hashes and pins the protocol.
Each trial has the same initial weights, fresh optimizer, frozen training pool,
PPO settings and budget. Seeds pair across methods, and method order alternates.
Only branching settings differ. Evaluations play full games from initial
positions, with equal White/Black counts and fixed seeds/opponents, including
the frozen initial checkpoint to avoid a saturated old-opponent comparison.
Evaluation runs at checkpoints without restarting the trainer or optimizer.
Graphs include evaluation, initialization and cloning wall time. The native
step count includes both player slots; learner transitions are half this total
in the fixed frozen-opponent layout. Inactive turns are logged separately.

`strength.png`/`strength.svg` show score versus agent steps and wall time. Live
TensorBoard includes PPO losses, environment steps/games per second, full and
new continuation lengths, requested/actual stage fractions, fallbacks, roots,
copy/manager timing, first-action divergence and color exposure. Clone event
windows overlap CPU enqueue work, so their times must not be summed into an
independent overhead estimate: external A/B wall time is authoritative.

To enable C later, prepare a fresh folder and use `--methods baseline random
entropy`. For a direct native run set `--branching.enabled=1
--branching.strategy=entropy`. Keep `--branching.verify_clones=0` for performance;
verification deliberately copies RNN memories back to the CPU.

## Validation and initial cost result

CPU tests cover complete independent game/history copies, both fogged
observations, TensorBoard stream writes and incompatible sweep-profile rejection.
CUDA tests compare both actual recurrent memories, replay collected logp/value,
check full sequence importance ratios at unchanged weights, differentiate
interior restores in both scan kernels, verify gradient cuts, exercise parallel
buffers/policy versions, and check frozen weights/color exposure. BF16 integration
also exercises the optional auxiliary reconstruction objective with live branches.
Final validation passed 17 focused CPU tests, four BF16 integration tests and
the native CUDA checks. With branching disabled, fresh one-player and two-player
training runs produced byte-identical policy checkpoints to the pre-branching
trainer. Policy metadata now records the actual physical assignment, including
the case where both players share the learner network.

```bash
/orcd/home/002/jumeng/gravel-road/.venv/bin/python -m unittest tests.test_live_branching
build/test_live_branching_cuda
build/test_board_reconstruction_cuda
build/test_darkchess_cuda
PATH=/orcd/home/002/jumeng/gravel-road/.venv/bin:$PATH PUFFER_CUDA_TESTS=1 \
  /orcd/home/002/jumeng/gravel-road/.venv/bin/python -m unittest tests.test_board_reconstruction_integration
```

An ABBA sequential benchmark used 4,194,304 agent steps per run, identical
512-by-4 weights, fixed opponents, full PPO work with learning rate zero, and
verification disabled. Baseline averaged **16.012 seconds**, random branching
**16.687 seconds**: **4.22% extra wall time**, including initialization and save.
About 46,600 restores/run shared about 16,700 live capture points; first actions
diverged about 27% of the time. Black exposure stayed near 50%. A snapshot copies
roughly 12 KB of game and recurrent state; it never simulates an opening to
reconstruct memory. This supports a small learning-efficiency trial, not a
claim that branching improves strength per hour.

Detailed timing artifacts are in `logs/branching_cost_20261014`. The short paired
learning trial is in `logs/branching_pilot_v2_20261014`; see its plots and the
checked-in report for results and limits.

The learning pilot ran two seeds and 12,582,912 agent steps per method per seed
(6,291,456 learner transitions each), evaluating at 0, 4.19M, 8.39M and 12.58M steps.
It took about 4.6 GPU minutes in total, including evaluations, with no full C run.

| Method | Initial fixed-pool score | Final score | Wall seconds/run |
|---|---:|---:|---:|
| Baseline | 86.035% | 87.042% | 67.630 |
| Random branching | 86.035% | 86.804% | 70.590 |

Scores average eight frozen neural opponents, including the starting checkpoint,
with 512 complete games per opponent, exactly half per color. A ninth uniform
opponent is measured separately. Branching's paired differences were -0.061 and
-0.415 percentage points. This small pilot does **not** establish a statistically
reliable disadvantage, but it provides no evidence of better strength per hour.
Keep the baseline as the operational default. The implementation remains an
optional experiment; no additional long run or entropy trial was launched.

![Short paired learning pilot](../reports/live-branching-strength.png)
