**PufferLib: Darkchess self-play and paragon cycles**

This is a Git-backed fork of [PufferAI/PufferLib](https://github.com/PufferAI/PufferLib), based on upstream commit `6ffa5b10dbbbe4d1e8288367c7d9d3acd3bad4a2` on `5.0`. The local branch is `darkchess/paragon-cycles`; the `upstream` remote retains PufferLib's history. [UPSTREAM.json](UPSTREAM.json) records the source provenance. Generated models, logs, reports, dependencies, and arena credentials are excluded from Git.

The native C environment implements MIT fog-of-war chess, using PufferLib's CUDA PPO/MinGRU trainer and Protein hyperparameter tuner. The current run uses **iterative paragon cycles**:

1. Start each trial from a **randomly initialized width-512, four-layer student**, with a fresh optimizer and recurrent memories. Every trial uses initialization seed 73 for comparable hyperparameter trials. The student loads no checkpoint. Train through self-play against the current policy and historical checkpoints from that trial, while a **separate frozen hero supplies teacher KL targets** on the student's fogged observations.
2. Evaluate the candidate against **every archived paragon**, including the latest hero: 256 games per opponent, split equally between colors. Protein maximizes the **minimum** opponent score.
3. Once every tuning matchup scores at least **90%**, stop launching trials, finish all trials already in progress, and run a separate confirmation: **2,048 games per opponent**, balanced colors, with a fresh seed.
4. If every confirmation matchup also reaches 90%, preserve the model as a new paragon, designate it as the hero, and start a fresh tuning cycle against the expanded archive. No paragon is removed.

The game score is `(wins + 0.5 * draws) / games`. A high average cannot compensate for an opponent below the threshold. Failed confirmations are recorded and tuning continues against the same pool. Evaluation processes opponents in batches of eight, so the archive can grow beyond eight policies. Each policy receives only its own fogged observations and has independent recurrent memory.

The registry is [logs/darkchess_paragons/registry.json](logs/darkchess_paragons/registry.json). Its writes are atomic, archived weights are hashed and read-only, and every cycle has a separate opponent identity, logs, and tuning history. Resume checks reject results from another pool, parent hero, observation format, entropy schedule, fixed discount, or search space. Promotion is local; arena uploads remain explicit.

Protein runs independent trials on separate GPUs under one coordinator. With six GPUs, `sweep.gpus=6` and `train.gpus=1` keep six trials in progress, replacing each as soon as it finishes and feeding every result to the shared tuner. Each trial trains and then evaluates every paragon on its assigned GPU. The CUDA match runner batches up to 256 games, loads every archived policy in its original shape, and uses FP32 inference. CPU code handles the game rules and legal-action sampling. GPU count can change without discarding completed observations; the archive and promotion threshold stay the same.

Both routine matches and promotion confirmations use GPU inference. The CPU evaluator remains a validation reference, and the arena submission still uses its portable CPU runtime. A full 1,280-game comparison took **30.17 seconds on CPU and 1.75 seconds on GPU (17.2× faster)** with identical win/draw/loss counts against all five paragons. See [evaluation benchmark](reports/darkchess_gpu_evaluation.json). Moving inference preserves the opponent identities, seeds, game counts and completed Protein observations.

**Entropy schedule and network inputs**

The training coefficient is:

```text
beta(epoch) = beta0 / (1 + epoch)^beta_alpha
```

An epoch is one PPO rollout/update, numbered from zero in each trial. The coefficient is a device scalar updated outside CUDA graph capture, and the PPO loss applies `beta * KL(policy || uniform_legal)`. It is neither sampled per game nor passed into the policy.

The tuner searches **seven parameters**: training budget (10–50 million agent steps), learning rate (`3e-5`–`0.003`), GAE lambda (`0.8`–`0.98`), `beta0` (`1e-4`–`0.1`, logarithmic), `beta_alpha` (`0`–`1.5`), **`teacher_coef0` (`0.001`–`10`, logarithmic)**, and **`teacher_alpha` (`0`–`1.5`)**. **Discount gamma is fixed at 1**. The student has **four MinGRU layers of width 512**, with **5,999,104 parameters**; the current frozen teacher P4 retains its original width 64 and four layers.

The policy loss includes `teacher_coef(epoch) * KL(teacher || student)`, where `teacher_coef(epoch) = teacher_coef0 / (1 + epoch)^teacher_alpha`. Protein tunes both the initial coefficient and its decay; defaults are 1 and 0.5. The teacher uses the same legal-action mask and fogged observations as the learner, maintains separate recurrent memory across every ply, and resets at episode boundaries. Targets are stored alongside each rollout and sliced with the matching learner minibatch. Illegal actions and forced no-ops have zero teacher gradient. The student chooses all its actions. Teacher weights are excluded from the optimizer, and their device-parameter hash is checked before and after training. Saved metrics include `train/teacher_coef`, `train/teacher_kl`, and `train/teacher_unchanged`. `--teacher=none` selects a separate ablation search.

The current profile is `gamma1_h512_a8192_m32768_mask64_random_teacher`. Each GPU runs **8,192 agents** (4,096 boards), a rollout horizon of 64, and **32,768-sample PPO minibatches**. One rollout contains 524,288 agent steps. Historical checkpoints are saved every 12 updates, about 6.29 million agent steps.

The earlier hero-initialized search remains available through `--initialization=hero` on the controller and qualification script. In that mode, [widen_darkchess_policy.py](scripts/widen_darkchess_policy.py) embeds the old encoder, all three projection blocks in every MinGRU layer, and the decoder into the wider network. New features have independent initialization; the old features initially ignore them and new decoder columns start at zero. The current random-initialization mode bypasses conversion and widening and initializes the entire network through the native CUDA initializer. Archived paragon weights remain unchanged.

Every training shape, initialization mode and teacher setting has separate Protein observations. Earlier tuned-discount runs remain under `cycle_NNNN`, small-model fixed-discount runs under `cycle_NNNN_gamma1`, and earlier wider runs under `cycle_NNNN_gamma1_h512_a8192_m32768` and its `_random` variant. Current runs use `cycle_NNNN_gamma1_h512_a8192_m32768_mask64_random_teacher`, starting a fresh search. The hero, paragon archive, evaluation opponents, seeds, and 90% promotion rule remain the same. Native resume guards also reject changes to the teacher checkpoint/hash/architecture and rollout-layout version.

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

The continuous sweep is Slurm job **61009**, requesting **six H200 GPUs, 48 CPUs, and 144 GiB host RAM** on any eligible node. The teacher handoff preserved 1,387 completed random-initialization trials and starts a separate search. GPU evaluation began earlier after an orderly drain of 3,336 completed wide-model trials and qualification on all six devices. Earlier search histories remain saved separately: 211 tuned-discount trials and 185 small-model fixed-discount trials. Pending single-GPU continuation **60747** was cancelled after the six-GPU handoff. The containing compact-worker allocation remains intact; its idle GPU was used temporarily for validation. Read [teacher-transition.json](logs/darkchess_paragons/teacher-transition.json) and [status.json](logs/darkchess_paragons/status.json) for the current search. Earlier launch records remain in [gpu-eval-transition.json](logs/darkchess_paragons/gpu-eval-transition.json), [wide-transition.json](logs/darkchess_paragons/wide-transition.json), [parallel-launch.json](logs/darkchess_paragons/parallel-launch.json), [gamma1-transition.json](logs/darkchess_paragons/gamma1-transition.json), and [worker-launch.json](logs/darkchess_paragons/worker-launch.json).

Job 61009 currently uses two-hour allocations to fit the scheduler's available window and automatically requeues, with no trial or cycle cap. New submissions default to six hours. The controller stops dispatching new trials about an hour before the allocation ends and lets all active trials finish. Queue delays may occur. Completed trials and promotions survive preemption; an interrupted trial's PPO optimizer is not restored.

Current output is `logs/darkchess-paragons-61009.out`; batch allocations use `logs/darkchess-paragons-JOB.out`. The log includes one failed qualification attempt caused by an unsupported INI override, fixed before retry 1 passed and resumed training. Current trial logs are under `logs/darkchess_paragons/cycles/cycle_NNNN_gamma1_h512_a8192_m32768_mask64_random_teacher/darkchess/`, with matching directories under `checkpoints/darkchess_paragons/`. Match details are in each checkpoint directory's `paragon_eval.json`. Confirmation reports are stored separately in the cycle's `confirmations/` directory. The earlier initialization handoff is recorded in [random-transition.json](logs/darkchess_paragons/random-transition.json); the teacher and mask-fix handoff is recorded in [teacher-transition.json](logs/darkchess_paragons/teacher-transition.json).

```bash
# Finish every active trial and stop future work:
touch logs/darkchess_paragons/STOP

# Stop the six-GPU allocation immediately:
scancel 61009
```

**Build and run**

CUDA 12.8, a host C++ compiler, and NCCL are required for training. The CPU arena runtime needs only a C compiler. The headless build does not require graphics libraries.

```bash
bash scripts/build_darkchess.sh cpu

# NCCL_HOME contains include/nccl.h and lib/libnccl.so.2.
NCCL_HOME=/path/to/nccl \
  DARKCHESS_TRAINER_OUT=build/puffer_darkchess_paragons_teacher \
  DARKCHESS_CUDA_TEST_OUT=build/test_darkchess_paragons_teacher_cuda \
  bash scripts/build_darkchess.sh cuda

python3 scripts/darkchess_paragons.py verify

# After the current run has stopped, and after intentionally removing STOP:
# Six independent trials, with eight CPUs and 24 GiB host RAM per trial:
bash scripts/launch_darkchess_paragons.sh \
  --gres=gpu:6 --cpus-per-task=48 --mem=144G
```

The current workspace can also find NCCL through `.deps/nccl/nvidia/nccl`. `NVCC_ARCH` defaults to `sm_90` for H200; override it on other devices. The controller and match wrapper use Python's standard library. An initial archive can be bootstrapped from an existing four-opponent league with `python3 scripts/darkchess_paragons.py bootstrap --old-league PATH --candidate SAVED_RUN.ini`. The candidate is confirmed before promotion. Keep the registry, logs, and model directories together when moving the run.

The batch script uses the Slurm allocation's GPU count, or an explicit `DARKCHESS_SWEEP_GPUS` override. Reserve at least eight CPUs per GPU. Each trainer uses eight OpenMP threads. For a deliberate handoff, `DARKCHESS_LOCK_WAIT_SECONDS` lets a new allocation qualify its GPUs and then wait for the existing coordinator to finish; the shared sweep lock prevents simultaneous writes to the search history. The default lock wait is zero. Direct controller launches accept `--gpus=N`.

**Validation and visualization**

The focused suite covers game rules and fog visibility, recurrent protocol behavior, legal masks, learner-only minibatches, entropy decay, mixed observation formats, checkpoint conversion, archive growth beyond eight models, per-opponent promotion, automatic cycle restarts, incompatible-history rejection, and Slurm stop/requeue behavior.

```bash
# With requirements-test.txt installed in a Python environment:
.venv/bin/python -m unittest tests.test_darkchess tests.test_darkchess_league \
  tests.test_paragons tests.test_widen_darkchess tests.test_sweep_job -v

# Inside an allocated GPU job:
python3 scripts/qualify_darkchess_paragons.py --gpus=6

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

[Open paragon Constellation](reports/darkchess_paragons_constellation.html). This is PufferLib's built-in viewer, exported into an offline HTML file with the current cycle's data. The perf/score axes show the **minimum score across all paragons**. Different opponent pools are kept in separate cycles. Standard PPO hyperparameters are selectable; the custom beta parameters are also present in the exported INI data. Browser assets and their provenance are cached under `.deps/constellation-web`; native rendering additionally needs Raylib and a display.

The dashboard refresh is scheduled in user `somo`'s crontab on `g0381` at **minutes 00 and 30 of every hour**, independently of Slurm training restarts. It runs `scripts/refresh_constellation.sh`, follows the active search directory and subsequent promotions, and writes `reports/darkchess_paragons_constellation.html`. Refreshes share a lock, and each scheduled attempt has a five-minute timeout. Output is appended to `logs/constellation/refresh.log`; scheduling details are in `logs/constellation/schedule.json`. The cron entry is marked `darkchess-constellation-half-hour` for identification or removal with `crontab -e` on that host.

GPU qualification checks finite-difference entropy and teacher-KL gradients, coefficient changes during CUDA graph replay, illegal-action masking, no-op handling, and every entry of the 2.45-billion-element rollout transpose on each device. It then launches one short trial per GPU at the **full production width and batch sizes**, verifying distinct GPU assignments, gamma fixed at 1, random student initialization, frozen teacher weights, enabled teacher-coefficient tuning, both logged power-law schedules, CUDA evaluation against every paragon on the same assigned device, and draining all active trials after the first target result. CPU/GPU parity tests cover recurrent logits and values across resets, mixed widths and depths, both observation formats, more than eight opponents, partial batches, balanced colors, real archived policies, and corrupt checkpoint rejection. CPU tests check initialization modes and incompatible teacher/layout history rejection. Earlier game qualification also passed 18,000 differential plies and 200 games against MIT's downloaded official referee.

**Arena submission**

```bash
python3 scripts/submit_darkchess.py CHECKPOINT.bin \
  --config SAVED_RUN.ini --output submissions/candidate.zip
```

Packaging validates model dimensions and finiteness, selects the observation format from the saved configuration, and produces a static x86-64 CPU bot. The ZIP uses an explicit source/runtime allowlist and excludes credentials. Add `--upload --activate` only to publish that candidate to the MIT arena. The team token is read from `FOW_TOKEN` or the ignored `.fow-token` file.

The earlier trial 5 was validated and activated as **Gravel Road version 1**. Its receipt is `submissions/leader_59199_trial5.receipt.json`. The official [rules](https://www.mit.edu/~6.7980/fow/?tab=rules), [submission instructions](https://www.mit.edu/~6.7980/fow/?tab=submit), and [starter referee](https://www.mit.edu/~6.7980/fow/starter/starter.zip) are the game authorities. Historical bot-scored runs and the fixed four-opponent sweep remain in their original log/checkpoint directories.
