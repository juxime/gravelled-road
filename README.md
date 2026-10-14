**PufferLib: Darkchess self-play and paragon cycles**

**Board-reconstruction experiment**

This worktree adds an optional auxiliary head to the existing recurrent PPO
agent. The current league in the parent workspace continues using its original
binary. Reconstruction is **off by default**.

The head is a linear classifier with bias on the final MinGRU features, producing
64 independent seven-class distributions: empty, enemy pawn, knight, bishop,
rook, queen, king. The 899 policy inputs and the policy/value decoder are unchanged.
Ground truth travels in a separate byte buffer; visible squares carry ignore
label 255. Targets use exactly the observation's player-relative rank orientation
and are recorded at the same pre-action instant, including across same-step resets
and both async rollout slots. Neither labels nor predictions feed the policy.

```text
objective = PPO_objective + reconstruction_lambda * mean_hidden_square_cross_entropy
```

The head gradient is added to PPO's feature gradient **before** recurrent
backpropagation. The existing sequence minibatches, initial states, terminal
masking, recurrent carry, optimizer, clipping and distributed gradient reduction
are retained. Only learner rows receive auxiliary gradients. Supervision includes
inactive-player observations because the recurrent policy observes every ply.
There is no class reweighting; the loss is normalized by the number of hidden
squares, with zero loss for a batch containing none. Distributed normalization
uses the total hidden-square count across ranks.

Enable it with the existing native trainer:

```bash
./build/puffer_darkchess train \
  --auxiliary.board_reconstruction=1 --train.reconstruction_lambda=0.1 \
  --base.run_id=aux_lambda_01 \
  --base.log_dir=logs/aux_lambda_01 --base.checkpoint_dir=checkpoints/aux_lambda_01
```

For the original PPO control, use `--auxiliary.board_reconstruction=0`. An enabled
head with `--train.reconstruction_lambda=0` is also supported; GPU regression tests
verify identical base policy checkpoints to disabled-head PPO for the tested run.

Base `.bin` checkpoints retain the existing policy-only FP32 format, so historical
opponents, GPU/CPU match runners and arena policy export still consume them.
The trainable reconstruction weights and bias are saved atomically alongside each
checkpoint as `.bin.recon`, with a versioned header. `auxiliary.head_load` accepts
`auto` (restore if present), `fresh` (reinitialize for a controlled experiment), or
`required` (reject missing/incompatible heads). Old policy checkpoints can thus
warm-start an enabled experiment. Keep both files to resume its auxiliary head.
As before, process restarts restore weights rather than optimizer moments.

The existing checkpoint league also accepts `--reconstruction-lambda=VALUE`.
Supply a **separate** `--state` directory per experiment; changing lambda in an
existing registry is rejected. Promoted bots retain their read-only reconstruction
sidecars, while ordinary snapshot pruning removes the matching sidecar too.

Training artifacts log:

- `aux/board_reconstruction_loss`: unweighted mean hidden-square cross-entropy.
- `aux/weighted_loss` and `aux/lambda`: the objective contribution and coefficient.
- `aux/hidden_piece_recall`: correct seven-way piece predictions / actual hidden
  enemy pieces. Wrong piece types and predictions of empty count as misses.
- `aux/hidden_occupancy_recall`: hidden enemy squares with `P(enemy) >= 0.5` / actual
  hidden enemy pieces, independent of piece type.
- `aux/occupancy_accuracy`: correct occupied/empty decisions on all hidden squares.
- `aux/hidden_squares` and `aux/hidden_enemy_pieces`: metric denominators. A metric
  with zero eligible samples is logged as zero; inspect its count before comparing.

These are training-minibatch diagnostics, not held-out reconstruction accuracy.
Occupancy accuracy alone can favor an empty-board predictor, so compare loss and
recall too. Muon normalizes matrix updates: lambda controls the shared
PPO/auxiliary gradient mixture, not a proportional learning-rate change for the
standalone head. Whether the auxiliary task improves playing strength requires
win-rate comparisons at matched training budgets.

For later **lambda-only** Protein tuning, explicitly freeze the other enabled
search dimensions and keep the same starting policy, head initialization, seeds
and evaluation opponents across trials:

```bash
./build/puffer_darkchess sweep \
  --auxiliary.board_reconstruction=1 --auxiliary.head_load=fresh \
  --sweep.train.reconstruction_lambda.enabled=1 \
  --sweep.train.total_timesteps.enabled=0 --sweep.train.learning_rate.enabled=0 \
  --sweep.train.gae_lambda.enabled=0 --sweep.train.beta0.enabled=0 \
  --sweep.train.beta_alpha.enabled=0 \
  --base.log_dir=logs/aux_lambda_sweep --base.checkpoint_dir=checkpoints/aux_lambda_sweep
```

The configurable log-scale lambda bounds default to `0.0001..1`; these are search
bounds, not a claim of an optimal range. Run lambda zero as a separate control.
Sweep resume checks reject incompatible auxiliary settings and fixed lambdas.
Use a fixed evaluation pool when comparing trials; adaptive league pools change
the difficulty and must not be treated as one common evaluation target.

For a bounded paired comparison, `scripts/tune_darkchess_reconstruction.py`
snapshots the current league and starts every trial from its newest frozen bot.
The default grid is lambda `0, 0.01, 0.1, 1`, seeds `73, 137`, and 25,165,824
agent steps per trial (12,582,912 learner steps, since half the rows are frozen
opponents). All other settings, policy weights, head initialization within each
seed, and evaluation games are matched. The copied pool never receives promotions.
This uses one GPU with a 45-minute wall-time cap; only final models are saved.

```bash
python3 scripts/tune_darkchess_reconstruction.py prepare \
  --folder logs/reconstruction_lambda_pilot \
  --registry /PATH/TO/ORIGINAL/WORKSPACE/logs/darkchess_checkpoint_league/registry.json
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 -u scripts/tune_darkchess_reconstruction.py run \
  --folder logs/reconstruction_lambda_pilot
```

Each candidate plays 512 color-balanced games per fixed opponent, including
uniform random. Selection uses mean **win rate against neural opponents**;
random and worst-opponent results remain separate. The selected positive lambda
and its zero controls are reevaluated using fresh game seeds on the same pool.
`protocol.json` pins input hashes; `status.json`, `results.json`, and
`comparison.csv` report progress, reconstruction metrics, paired seed differences,
and final evaluations. Two seeds give a pilot comparison rather than strong
evidence of a general playing-strength improvement.

Record a game and open its portable HTML replay:

```bash
python3 scripts/record_darkchess_reconstruction.py PATH/TO/CHECKPOINT.bin \
  --opponent uniform_random --color white --output reports/reconstruction-replay.html
```

The command infers the learner dimensions, loads its `.recon` sidecar, and records
both recurrent memories advancing every ply. Use a frozen neural checkpoint as
`--opponent` and supply `--opponent-hidden` / `--opponent-layers` for a different
architecture. The replay compares **observed / predicted / actual** boards, with
a ply slider, playback, per-square class probabilities, hidden-square metrics and
an optional prediction-error overlay. Actual board data is read only for recording
and diagnostics after the policy's forward pass. No external service is required.

Focused checks (inside an allocated GPU for the last two commands):

```bash
python3 -m unittest tests.test_board_reconstruction
./build/test_board_reconstruction_cuda
PUFFER_CUDA_TESTS=1 python3 -m unittest tests.test_board_reconstruction_integration
```

This is a Git-backed fork of [PufferAI/PufferLib](https://github.com/PufferAI/PufferLib), based on upstream commit `6ffa5b10dbbbe4d1e8288367c7d9d3acd3bad4a2` on `5.0`. The `upstream` remote retains PufferLib's history. [UPSTREAM.json](UPSTREAM.json) records the source provenance. Generated models, logs, reports, dependencies, and arena credentials are excluded from Git.

**Continuing checkpoint league**

`scripts/darkchess_checkpoint_league.py` continues the width-512, four-layer learner
from the uniform-random training checkpoint. At every 6.29M agent steps it evaluates
256 fresh, color-balanced games against each selected frozen bot and uniform random.
At least 90% **wins against every opponent** triggers an independent 1,024-game
confirmation per opponent. Only another 90% win rate freezes a new, read-only bot.
Draws do not count as wins. These are observed win rates, not confidence bounds.

The neural pool contains the four newest bots and up to four distinct bots sampled
uniformly from the older archive. It stays fixed until promotion. All archived bots
remain available. Half of neural games face the newest bot; seven fixed inference
slots share the remainder across the other selected bots. With fewer than eight
bots, slots repeat the available opponents. Each new game independently has a 10%
chance of using uniform random instead. Colors are randomized during training.
The learner and optimizer continue through evaluations and promotions; replacing
opponents starts fresh games and recurrent states. Training uses synchronous
rollouts so no prefetched data crosses a pool change. Frozen rows never enter PPO.

The durable registry, archive, evaluation reports, and active trainer log live under
`logs/darkchess_checkpoint_league/`. Only the latest two ordinary learner snapshots
are retained; promoted bots are never pruned. A Slurm restart restores the latest
network weights and pool, with a fresh optimizer. The 32 GiB / one-GPU / eight-CPU
job requeues after preemption and before its 48-hour wall limit:

```bash
sbatch scripts/darkchess_checkpoint_league.sbatch \
  --initial-weights checkpoints/darkchess_random/darkchess/uniform_random_20261014_1747/0000000099614720.bin
# Finish at the next saved checkpoint and stop:
touch logs/darkchess_checkpoint_league/STOP
```

**Earlier paragon-cycle experiments**

The native C environment implements MIT fog-of-war chess, using PufferLib's CUDA PPO/MinGRU trainer and Protein hyperparameter tuner. The earlier run uses **iterative paragon cycles**:

1. Start each trial from a **randomly initialized width-512, four-layer student**, with a fresh optimizer and recurrent memories. Every trial uses initialization seed 73. Train through self-play against the current policy and historical checkpoints from that trial. Two independent searches use three GPUs each: one has a **separate frozen hero supplying decaying teacher KL targets**, and the other loads **no teacher**. Both use the corrected action-mask path and otherwise identical search bounds and training shapes.
2. Evaluate the candidate against **every archived paragon**, including the latest hero: 256 games per opponent, split equally between colors. Protein maximizes the **minimum** opponent score.
3. Once every tuning matchup scores at least **90%**, stop launching trials, finish all trials already in progress, and run a separate confirmation: **2,048 games per opponent**, balanced colors, with a fresh seed.
4. Promote only if the **95% simultaneous lower confidence bound on win probability is at least 90% against every paragon**. Bounds use exact one-sided Clopper-Pearson intervals separately for each color, with Bonferroni correction across opponents and colors; each opponent's bound averages the two color bounds. Draws count as non-wins for this gate. The confidence statement applies to each fresh confirmation, not to an unlimited sequence of confirmations. Preserve the new paragon, designate it as hero, and restart both searches against the expanded archive. No paragon is removed; earlier promotions are retained.

The game score is `(wins + 0.5 * draws) / games`. A high average cannot compensate for an opponent below the threshold. Failed confirmations are recorded and tuning continues against the same pool. Evaluation processes opponents in batches of eight, so the archive can grow beyond eight policies. Each policy receives only its own fogged observations and has independent recurrent memory.

The registry is [logs/darkchess_paragons/registry.json](logs/darkchess_paragons/registry.json). Its writes are atomic, archived weights are hashed and read-only, and every cycle has a separate opponent identity, logs, and tuning history. Resume checks reject results from another pool, parent hero, observation format, entropy schedule, fixed discount, or search space. Promotion is local; arena uploads remain explicit.

One Python coordinator owns the archive and runs **two Protein tuners**, each with `sweep.gpus=3` and `train.gpus=1`. Their CUDA device sets and histories are disjoint. Each tuner refills its own free GPUs as trials finish. When either arm reaches the tuning threshold, the coordinator drains both before confirming candidates and modifying the archive. Each trial trains and then evaluates all paragons on its assigned GPU. The CUDA match runner batches up to 256 games and loads every archived policy in its original shape for FP32 inference. CPU code handles rules and legal-action sampling.

Both routine matches and promotion confirmations use GPU inference. The CPU evaluator remains a validation reference, and the arena submission still uses its portable CPU runtime. A full 1,280-game comparison took **30.17 seconds on CPU and 1.75 seconds on GPU (17.2× faster)** with identical win/draw/loss counts against all five paragons. See [evaluation benchmark](reports/darkchess_gpu_evaluation.json). Moving inference preserves the opponent identities, seeds, game counts and completed Protein observations.

**Entropy schedule and network inputs**

The training coefficient is:

```text
beta(epoch) = beta0 / (1 + epoch)^beta_alpha
```

An epoch is one PPO rollout/update, numbered from zero in each trial. The coefficient is a device scalar updated outside CUDA graph capture, and the PPO loss applies `beta * KL(policy || uniform_legal)`. Its policy gradient is the standard entropy-bonus gradient: the uniform KL adds only a constant to the reported loss. The change is the power-law schedule. The coefficient is neither sampled per game nor passed into the policy.

Both tuners search training budget (**50–500 million agent steps**), learning rate (**`3e-5`–`0.03`**), GAE lambda (**`0.5`–`0.995`**), `beta0` (`1e-4`–`0.1`, logarithmic), and `beta_alpha` (`0`–`1.5`). The teacher arm additionally tunes **`teacher_coef0` (`1e-4`–`1`, logarithmic)** and **`teacher_alpha` (`0.25`–`1.5`)**. Teacher influence must decay. The common default budget is 100M steps. Protein's suggestion-cost target remains 1,800 seconds; this is a modeled cost constraint, not a hard per-trial timeout. **Discount gamma stays fixed at 1**. The student has four MinGRU layers of width 512, with **5,999,104 parameters**; P4 remains a frozen width-64, four-layer teacher.

The teacher arm adds `teacher_coef(epoch) * KL(teacher || student)`, where `teacher_coef(epoch) = teacher_coef0 / (1 + epoch)^teacher_alpha`; defaults are **0.1 and 0.5**. The teacher uses the learner's legal-action mask and fogged observations, with independent recurrent memory that advances every ply and resets at episode boundaries. Illegal moves and forced no-ops have zero teacher gradient. The student chooses its own actions. Teacher weights are outside the optimizer, and their device hash is checked before and after training. `--teacher=paired` runs both independent searches; `--teacher=none` or `hero` runs one arm alone.

The new profiles are `gamma1_h512_a8192_m32768_mask64_long_ply10000_random` and its `_teacher` variant. Each GPU runs **8,192 agents**, a horizon of 64, and **32,768-sample PPO minibatches**. Half the boards face a historical opponent; the others have two learners. Thus 6,144 of 8,192 rows belong to the learner, and each 524,288-step rollout produces **twelve optimizer updates** at replay ratio 1. The older 1,024-agent/4,096-minibatch layout also produced twelve updates per rollout, so the larger shape has eight times fewer updates per sample. Throughput alone does not establish learning efficiency. New logs include exact `train/optimizer_updates` and `train/optimizer_updates_per_second`; current optimizer metrics are saved even when the final rollout has no completed episodes. Historical checkpoints remain spaced every 12 rollout updates, about 6.29M agent steps. Batch sizes are held equal across the two arms to isolate the teacher comparison.

The earlier hero-initialized search remains available through `--initialization=hero` on the controller and qualification script. In that mode, [widen_darkchess_policy.py](scripts/widen_darkchess_policy.py) embeds the old encoder, all three projection blocks in every MinGRU layer, and the decoder into the wider network. New features have independent initialization; the old features initially ignore them and new decoder columns start at zero. The current random-initialization mode bypasses conversion and widening and initializes the entire network through the native CUDA initializer. Archived paragon weights remain unchanged.

Every training shape, initialization mode and teacher setting has separate Protein observations. Earlier searches, including the **514-trial non-decaying-teacher search**, remain unchanged in their original directories. Both revised arms start fresh under the `_long_ply10000` profile. The same five frozen paragons are retained. Native resume guards reject incompatible search bounds, teacher checkpoints, rollout layouts and draw caps.

Training and evaluation now use the official **10,000-ply draw limit**. The observation's ply feature remains `ply / 1000`, preserving the input scale expected by all archived checkpoints. The new cap changes the evaluation manifest identity and does not relabel earlier match results.

The `mask64` profile fixes a large-batch bug: `64 × 8192 × 4673 = 2,449,997,824` action-mask entries overflowed the old signed 32-bit transpose count and indexing. The corrected path uses 64-bit sizes and offsets, checks kernel launch errors, and asserts that learner masks contain a legal action. A GPU regression verifies every entry of the full production-size transpose. **Earlier 8,192-agent training runs were affected and are retained only as historical results, not a valid comparison of the wider architecture's learning ability.** The smaller archived paragons were trained below this size boundary.

The [competition budget](https://www.mit.edu/~6.7980/fow/) publishes two physical CPU cores/four threads shared by the bots, 4 GiB per bot, 15 seconds for initialization, and a 180-second clock plus 2 seconds per move. On the test CPU, the portable width-512 policy averaged **3.50 ms per observation** with **24.0 MB of FP32 weights**. Width 1,024 also fit these limits; width 512 delivered higher measured training throughput. These are local timing measurements, not an arena-host benchmark.

On one H200 with eight CPU cores and a fixed 4.19-million-step benchmark, the original width-64/1,024-agent/4,096-minibatch setup delivered **133k training agent steps/s**. Width 512 with 8,192 agents and a 32,768 minibatch delivered **454k steps/s**, using about **26.2 GiB peak VRAM**. Doubling that minibatch gave only a small additional throughput gain, so the selected setup keeps more optimizer updates. Reports: [CPU inference](reports/darkchess_sizing_cpu.json) and [training, power, and memory](reports/darkchess_sizing_training.json). Match strength is still determined by the paragon evaluations.

The new observation format has **899 floats**: 64 squares × 14 one-hot categories (empty, six own pieces, six opponent pieces, unknown), followed by normalized ply count, whether it is the player's turn, and a constant 1. Black's ranks are flipped into the player's perspective. The network is a linear encoder, stacked MinGRUs, and a linear head with **4,673 action logits plus a value**. Actions encode 64 source squares × 73 move types, plus a no-op used only by the inactive player. Legal masks exclude illegal moves and prevent the active player from passing. Both memories advance on every ply.

Legacy 901-input policies remain valid opponents. They receive their original fixed conditioning, `beta=0.001`, at evaluation. When initializing training from a legacy hero, [convert_darkchess_policy.py](scripts/convert_darkchess_policy.py) folds its two constant beta-input contributions into the existing constant input column. This removes the conditioning inputs while preserving the encoder's mathematical output, up to floating-point rounding. New arena bundles use observation format 2; the runtime supports formats 1 and 2.

**Initial archive and current allocation**

The first four paragons came from the earlier self-play sweep. Trial 234 passed a fresh 8,192-game confirmation, with scores **96.80%, 95.31%, 92.04%, and 96.63%** against them, and became the initial hero for the new cycles.

| Paragon | Source trial | Width × layers | Role at startup |
|---|---:|---:|---|
| p0000 | 79 | 64 × 3 | Initial opponent |
| p0001 | 5 | 128 × 3 | Initial opponent |
| p0002 | 47 | 64 × 4 | Initial opponent |
| p0003 | 19 | 64 × 2 | Initial opponent |
| p0004 | 234 | 64 × 4 | First promoted hero |

The paired experiment uses six H200 GPUs, 48 CPUs and 144 GiB host RAM inside the existing week-long `node8-a` allocation **55295** on `g0374`. The holder task runs [run_darkchess_paragons_holder.sh](scripts/run_darkchess_paragons_holder.sh), which creates exclusive six-GPU steps lasting up to **24 hours** and continues in another step after a clean drain. The remaining two GPUs are outside this step. Only the holder manages its containing allocation's requeue policy. Standalone submissions also default to 24 hours.

Dispatch stops **35 minutes before the actual step/allocation deadline**, leaving time for the longer 500M-step trials, setup and evaluation. A persistent per-allocation drain file closes startup signal gaps; the native sweep also installs its signal handler before CUDA setup or history replay. Completed observations survive restarts. An interrupted trial's PPO optimizer is not restored.

Read [status.json](logs/darkchess_paragons/status.json) for both active arm directories and the current job/step. Logs are `logs/darkchess-paragons-55295.out` and `.err`. Each arm keeps its own trial INIs, checkpoints, `paragon_eval.json` reports and confirmation decisions. The 514-trial teacher history and all earlier searches remain intact. The old pending job 61009 is replaced by the holder task. Deployment evidence is in [long-transition.json](logs/darkchess_paragons/long-transition.json); earlier records include [teacher-transition.json](logs/darkchess_paragons/teacher-transition.json) and [random-transition.json](logs/darkchess_paragons/random-transition.json).

To finish all active trials and stop the holder task:

```bash
touch logs/darkchess_paragons/STOP
```

For an immediate stop, cancel only the job **step** recorded in `status.json`. The containing allocation belongs to the holder.

**Build and run**

CUDA 12.8, a host C++ compiler, and NCCL are required for training. The CPU arena runtime needs only a C compiler. The headless build does not require graphics libraries.

```bash
bash scripts/build_darkchess.sh cpu

# NCCL_HOME contains include/nccl.h and lib/libnccl.so.2.
NCCL_HOME=/path/to/nccl \
  DARKCHESS_TRAINER_OUT=build/puffer_darkchess_paragons_long \
  DARKCHESS_CUDA_TEST_OUT=build/test_darkchess_paragons_long_cuda \
  DARKCHESS_EVAL_OUT=build/evaluate_darkchess_gpu_long \
  bash scripts/build_darkchess.sh cuda

python3 scripts/darkchess_paragons.py verify

# After the current run has stopped, and after intentionally removing STOP:
# Six independent trials, with eight CPUs and 24 GiB host RAM per trial:
bash scripts/launch_darkchess_paragons.sh \
  --gres=gpu:6 --cpus-per-task=48 --mem=144G
```

The current workspace can also find NCCL through `.deps/nccl/nvidia/nccl`. `NVCC_ARCH` defaults to `sm_90` for H200; override it on other devices. The controller and match wrapper use Python's standard library. An initial archive can be bootstrapped from an existing four-opponent league with `python3 scripts/darkchess_paragons.py bootstrap --old-league PATH --candidate SAVED_RUN.ini`. The candidate is confirmed before promotion. Keep the registry, logs, and model directories together when moving the run.

The batch script uses the Slurm allocation's GPU count, or an explicit `DARKCHESS_SWEEP_GPUS` override. Reserve at least eight CPUs per GPU. Each trainer uses eight OpenMP threads. For a deliberate handoff, `DARKCHESS_LOCK_WAIT_SECONDS` lets a new allocation qualify its GPUs and then wait for the existing coordinator to finish; the shared sweep lock prevents simultaneous writes to the search history. The default lock wait is zero. Direct controller launches accept `--gpus=N --teacher=paired` for an even GPU count, or `--teacher=hero` / `none` for one arm.

**Validation and visualization**

The focused suite covers game rules and fog visibility, recurrent protocol behavior, legal masks, learner-only minibatches, entropy decay, mixed observation formats, checkpoint conversion, archive growth beyond eight models, per-opponent promotion, automatic cycle restarts, incompatible-history rejection, and Slurm stop/requeue behavior.

```bash
# With requirements-test.txt installed in a Python environment:
.venv/bin/python -m unittest tests.test_darkchess tests.test_darkchess_league \
  tests.test_paragons tests.test_widen_darkchess tests.test_sweep_job -v

# Inside an allocated GPU job:
python3 scripts/qualify_darkchess_paragons.py --gpus=6 --teacher=paired

# CPU/GPU inference and match parity, inside a one-GPU allocation:
PUFFER_CUDA_TESTS=1 python3 -m unittest tests.test_darkchess_gpu_eval -v
# Compare a completed trial against every paragon on both backends:
python3 scripts/benchmark_darkchess_gpu_eval.py PATH_TO_COMPLETED_TRIAL.ini

# On one otherwise idle allocated GPU, repeat the sizing comparison:
python3 scripts/benchmark_darkchess_training.py --hero=p0004

bash scripts/build_constellation.sh
python3 scripts/constellation_darkchess.py
# Refresh once, with a 30-minute browser reload interval:
bash scripts/refresh_constellation.sh
# Follow the current cycle as new heroes are promoted:
python3 scripts/constellation_darkchess.py --watch 30
```

[Teacher Constellation](reports/darkchess_paragons_constellation.html) and [baseline Constellation](reports/darkchess_baseline_constellation.html). This is PufferLib's built-in viewer, exported into an offline HTML file with the current cycle's data. The perf/score axes show the **minimum score across all paragons**. Different opponent pools are kept in separate cycles. Standard PPO hyperparameters are selectable; the custom beta parameters are also present in the exported INI data. Browser assets and their provenance are cached under `.deps/constellation-web`; native rendering additionally needs Raylib and a display.

The dashboard refresh is scheduled in user `somo`'s crontab on `g0381` at **minutes 00 and 30 of every hour**, independently of Slurm training restarts. It runs `scripts/refresh_constellation.sh`, follows the active search directory and subsequent promotions, and writes both teacher and baseline dashboards when the paired experiment is active. Refreshes share a lock, and each scheduled attempt has a five-minute timeout. Output is appended to `logs/constellation/refresh.log`; scheduling details are in `logs/constellation/schedule.json`. The cron entry is marked `darkchess-constellation-half-hour` for identification or removal with `crontab -e` on that host.

GPU qualification checks finite-difference entropy and teacher-KL gradients, coefficient changes during CUDA graph replay, illegal-action masking, no-op handling, and every entry of the 2.45-billion-element rollout transpose on each device. It then launches one short trial per GPU at the **full production width and batch sizes**, verifying distinct GPU assignments, gamma fixed at 1, random student initialization, frozen teacher weights, enabled teacher-coefficient tuning, both logged power-law schedules, CUDA evaluation against every paragon on the same assigned device, and draining all active trials after the first target result. CPU/GPU parity tests cover recurrent logits and values across resets, mixed widths and depths, both observation formats, more than eight opponents, partial batches, balanced colors, real archived policies, and corrupt checkpoint rejection. CPU tests check initialization modes and incompatible teacher/layout history rejection. Earlier game qualification also passed 18,000 differential plies and 200 games against MIT's downloaded official referee.

**Arena submission**

```bash
python3 scripts/submit_darkchess.py CHECKPOINT.bin \
  --config SAVED_RUN.ini --output submissions/candidate.zip
```

Packaging validates model dimensions and finiteness, selects the observation format from the saved configuration, and produces a static x86-64 CPU bot. The ZIP uses an explicit source/runtime allowlist and excludes credentials. Add `--upload --activate` only to publish that candidate to the MIT arena. The team token is read from `FOW_TOKEN` or the ignored `.fow-token` file.

The earlier trial 5 was validated and activated as **Gravel Road version 1**. Its receipt is `submissions/leader_59199_trial5.receipt.json`. The official [rules](https://www.mit.edu/~6.7980/fow/?tab=rules), [submission instructions](https://www.mit.edu/~6.7980/fow/?tab=submit), and [starter referee](https://www.mit.edu/~6.7980/fow/starter/starter.zip) are the game authorities. Historical bot-scored runs and the fixed four-opponent sweep remain in their original log/checkpoint directories.
