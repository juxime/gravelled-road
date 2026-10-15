# Bounded tuning of the three learners

The learning-rate-only screen completed on October 15, 2026. Nine trials each
received 2,097,152 agent steps and the same frozen eight opponents. Total
training/evaluation process time was 644.6 seconds (10.7 minutes), sharing the
existing GPU with production.

| Learner | 0.0001 | 0.0003 control | 0.0006 |
| --- | ---: | ---: | ---: |
| Baseline | 78.61% | 78.32% | 84.18% |
| Reconstruction | 98.63% | 98.83% | 98.83% |
| Branching | 69.53% | 74.90% | 90.43% |

These are single-seed, balanced-color win rates against the fixed pool, not a
causal comparison between methods. λ and branching parameters were not varied.
After review, the user chose **0.0006 for all three production learners**. They
were resumed from their latest saved weights. `train.beta_epoch_offset` and the
recorded worker epoch keep the power-law exploration schedule from resetting.
Frozen checkpoints now record that epoch and their learning rate too. Future
sweeps designate the active rate as the control and avoid duplicate candidates.

The initial sweep is prepared separately from `logs/shared_league`. Preparing it
copies immutable frozen models and writes commands; it starts no games or GPU
processes. Live training keeps running. The runner has no promotion callback and
never changes the production registry, checkpoints, pool, or hyperparameters.

## First screen

Change one factor at a time, leaving the architecture, recurrent carry, horizon
64, minibatches, legal-action masking, and other PPO settings unchanged.

| Learner | Candidates |
| --- | --- |
| All three | Learning rate `0.0001`, `0.0003` (original control), `0.0006` |

There are **9 unique configurations**: three learning rates for each of the
three learners. Learning rate is the only parameter varied. Reconstruction
keeps λ=0.1 and branching retains its current settings, including 20% requested
fresh-game starts. Entropy/exploration, clipping, model size, and snapshot spacing
are held fixed in this screen.

Branching retains learner-turn snapshots, five capture opportunities per game,
2–4 eligible-turn spacing, three distinct untrained setup moves per snapshot,
and training on the original trajectory. Middle:end snapshot starts retain a
2:1 ratio. The requested probabilities can differ from actual starts while the
snapshot cache warms up; compare the recorded branching metrics too. Each
candidate starts with an empty cache, as a native trainer restart does today.

## Matched comparisons

The preparation pins a single snapshot of the current eight neural opponents,
including their order and existing training weights. It copies all models and
their hashes into the experiment directory. Later production promotions do not
change the tuning pool. There are no uniform-random opponents.

For each method, every candidate uses the same latest frozen checkpoint,
including the trained reconstruction head where applicable. All candidates
start with a fresh optimizer and the same training seed (73). The
three methods start from different existing networks: this tunes how to
continue each network; it cannot establish which method learns best from a
common initialization.

Native checkpoints do not restore the entropy schedule epoch. Simply restarting
the production schedule would reset exploration to β=0.02, far above its level
at these mature checkpoints. The sweep instead holds entropy constant at each
starting checkpoint's existing schedule value, inferred from its original local
run step. Every candidate within a method uses the same value. This is a short
continuation screen, rather than a test of entropy restarts. Recurrent states
start fresh for new games, then carry across rollout boundaries as in production;
the current checkpoint format does not resume in-flight games or optimizer state.

Each trial gets **2,097,152 agent steps** (16 rollouts at 2,048 agents), for
**18,874,368 agent steps** across 9 trials. Only trials that finish the full
budget count. Record wall time and actual training/branching metrics alongside
win rate to compare compute efficiency. This pilot is short and may yield no
clear winner.

Before training, evaluate each starting model; afterward, evaluate each candidate
against exactly the same frozen eight opponents, with **128 games per opponent**
(64 White, 64 Black) and identical evaluation seeds. That is 1,024 games per
evaluation, and 12,288 games for the entire screen including initial checks.
Selection uses mean win rate, and reports worst-opponent win rate, draw-adjusted
score, White/Black win rates, and the difference from the matching current-setting
control. The existing evaluator rejects invalid moves or unbalanced colors.

Controls run first; other trials use a fixed randomized order. Run one tuning
process at a time on the allocation's two spare physical CPU cores. Production
learners keep their cores but share the GPU, so they may temporarily slow down.
The runner caps **cumulative training/evaluation process time at 20 minutes**,
including resumed invocations. It stops an unfinished command at the cap and
does not count a partial trial. The cap may prevent completing all 9 trials;
it is not a prediction that they will all finish in 20 minutes. Completed
training checkpoints can resume evaluation without repeating training.

The user approved 0.0006 after this preliminary screen. A stronger confirmation
would compare that candidate with its original control using at least two fresh
training seeds, longer equal budgets, fresh evaluation seeds, and direct
color-balanced matches. That confirmation round has not been run.

## Commands

Preparation only (safe on a CPU/login node):

```sh
../../.venv/bin/python scripts/tune_darkchess_shared.py prepare \
  --state logs/shared_league --folder logs/new_lr_sweep
```

After the sweep has been reviewed, run inside a full 8-CPU GPU allocation:

```sh
../../.venv/bin/python scripts/tune_darkchess_shared.py run \
  --folder logs/new_lr_sweep
```

Do not submit a new GPU job just to prepare the sweep. `protocol.json` records
the exact inputs and budgets; `commands/` contains every native training command;
`status.json` distinguishes preparation, training, evaluation, and completion;
`results.json` contains scores and paired control differences. Read-only inputs
and code/config hashes are checked before running. Keep a prepared experiment's
files unchanged; use a new directory for a different protocol.
