# Isolated exploration screen

This experiment compares two continuations of the same frozen reconstruction
policy and trained reconstruction head. The live PPO learner and offline
pretrainer continue independently. No candidate is automatically promoted,
added to the live pool, or uploaded to the play site.

The control holds the starting checkpoint's current power-law entropy
coefficient constant. The candidate uses a constant coefficient of 0.001.
Both use learning rate 0.0009, reconstruction lambda 0.1, the same training
seed and a fresh optimizer. They receive 6,291,456 agent steps (48 rollouts of
2,048 agents x 64 frames) each. Games start from reset; recurrent state carries
across rollouts and resets on terminal games, as in the live learner. True
boards remain auxiliary targets only.

Preparation copies and hashes the starting policy/head, eight frozen opponents,
the mixed/opening fallback, all binaries and native configuration files. The
training split stays 75% frozen pool, 15% mixed opponent with 40% shallow
Stockfish moves, and 10% opening opponent with the current fixed prefix length.
Every opponent stays fixed during the screen. There are no promotion callbacks
or reads of the live curriculum file in either training continuation.

Before training and after each continuation, evaluate against:

- The same mixed opponent: 512 games on each of two evaluation seeds.
- Pure shallow Stockfish: 512 games on each of the same two seeds.
- The same eight frozen neural opponents: 128 games per opponent.

All checks balance colors and reject incomplete outcome counts, invalid actions
and engine errors. Evaluation disables the PPO engine cache. The exact policy
and reconstruction head hashes, command lines, seed-level outcomes, training
metrics and timings are retained with the result.

The experiment uses two CPU cores disjoint from both active learners and shares
the existing allocated GPU. The runner kills only its own subprocess group if
its ten-minute training/evaluation wall budget expires. An unfinished arm does
not count as a completed equal-budget comparison. This is a single-training-seed
pilot; small win-rate differences need confirmation and are not causal evidence
that an exploration setting will improve long-run strength.

Run inside the existing allocation:

```bash
python scripts/tune_darkchess_exploration.py \
  --state /absolute/path/to/shared_league \
  --folder /absolute/path/to/new/experiment \
  --steps 6291456
```

The output folder must be new and outside live league state. The two command
files must differ only in the entropy coefficient and their output names;
preparation asserts this before any GPU work.

## October 17 result

The screen completed in 309.95 seconds on the existing GPU. Both arms started
from b0586 (13,784,580,096 previous agent steps), its trained reconstruction
head, and pool version 568. Each finished all 6,291,456 agent steps. The
control's coefficient was 0.00006631393050534498; the candidate used 0.001.
The mixed fallback was frozen at b0586 throughout both arms and all checks.

| Fixed evaluation | Starting model | Control | Higher exploration |
| --- | ---: | ---: | ---: |
| Mixed partner wins / 1,024 | 832 (81.25%) | 827 (80.76%) | 802 (78.32%) |
| Pure Stockfish wins / 1,024 | 1 (0.10%) | 6 (0.59%) | 4 (0.39%) |
| Eight-bot pool wins / 1,024 | 959 (93.65%) | 1,021 (99.71%) | 1,020 (99.61%) |

The candidate's last-16-log mean policy entropy was 0.03410 versus 0.03318 for
the control, about 2.8% higher despite the roughly 15-fold larger coefficient.
Mean approximate KL remained small for both (0.000112 versus 0.000116).
Reconstruction CE was 0.08278 versus 0.08182. No invalid actions or engine
errors occurred in the fixed evaluations.

This pilot provides no evidence for adopting the higher coefficient. The
observed mixed win-rate difference was -2.44 percentage points; a short,
single-training-seed comparison does not establish a reliable disadvantage
either. Pure-Stockfish successes were too rare to distinguish the settings.
The seed-level counts and timings are in `logs/exploration_20261017/results.json`;
`protocol.json`, the two command files and `analysis.json` preserve the setup,
paired-parameter checks, immutable hashes and interpretation. Stockfish's
internal stochastic choices need not be identical across executions despite
using the same training seed and engine settings.

The live learner remains unchanged; neither experimental model was promoted
or deployed. The original PPO process and independent pretrainer continued
during the screen.
