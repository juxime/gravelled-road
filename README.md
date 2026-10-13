**PufferLib: Darkchess self-play and paragon cycles**

This is a Git-backed fork of [PufferAI/PufferLib](https://github.com/PufferAI/PufferLib), based on upstream commit `6ffa5b10dbbbe4d1e8288367c7d9d3acd3bad4a2` on `5.0`. The local branch is `darkchess/paragon-cycles`; the `upstream` remote retains PufferLib's history. [UPSTREAM.json](UPSTREAM.json) records the source provenance. Generated models, logs, reports, dependencies, and arena credentials are excluded from Git.

The native C environment implements MIT fog-of-war chess, using PufferLib's CUDA PPO/MinGRU trainer and Protein hyperparameter tuner. The current run uses **iterative paragon cycles**:

1. Start each trial from the latest hero's weights, with a fresh optimizer and recurrent memories. Train through self-play against the current policy and historical checkpoints from that trial, initially including the hero.
2. Evaluate the candidate against **every archived paragon**, including the latest hero: 256 games per opponent, split equally between colors. Protein maximizes the **minimum** opponent score.
3. Once every tuning matchup scores at least **90%**, stop launching trials, finish all trials already in progress, and run a separate confirmation: **2,048 games per opponent**, balanced colors, with a fresh seed.
4. If every confirmation matchup also reaches 90%, preserve the model as a new paragon, designate it as the hero, and start a fresh tuning cycle against the expanded archive. No paragon is removed.

The game score is `(wins + 0.5 * draws) / games`. A high average cannot compensate for an opponent below the threshold. Failed confirmations are recorded and tuning continues against the same pool. Evaluation processes opponents in batches of eight, so the archive can grow beyond eight policies. Each policy receives only its own fogged observations and has independent recurrent memory.

The registry is [logs/darkchess_paragons/registry.json](logs/darkchess_paragons/registry.json). Its writes are atomic, archived weights are hashed and read-only, and every cycle has a separate opponent identity, logs, and tuning history. Resume checks reject results from another pool, parent hero, observation format, entropy schedule, fixed discount, or search space. Promotion is local; arena uploads remain explicit.

Protein runs independent trials on separate GPUs under one coordinator. With six GPUs, `sweep.gpus=6` and `train.gpus=1` keep six trials in progress, replacing each as soon as it finishes and feeding every result to the shared tuner. Each trial trains on its GPU, then evaluates every paragon on CPU. GPU count can change without discarding completed observations; the archive and promotion threshold stay the same.

**Entropy schedule and network inputs**

The training coefficient is:

```text
beta(epoch) = beta0 / (1 + epoch)^beta_alpha
```

An epoch is one PPO rollout/update, numbered from zero in each trial. The coefficient is a device scalar updated outside CUDA graph capture, and the PPO loss applies `beta * KL(policy || uniform_legal)`. It is neither sampled per game nor passed into the policy.

The tuner searches **five parameters**: training budget (10–50 million agent steps), learning rate (`3e-5`–`0.003`), GAE lambda (`0.8`–`0.98`), `beta0` (`1e-4`–`0.1`, logarithmic), and `beta_alpha` (`0`–`1.5`). **Discount gamma is fixed at 1**, so terminal outcomes are not discounted with time. The initial defaults are `beta0=0.02`, `beta_alpha=0.5`. Width and layer count stay equal to the hero's architecture so its weights can initialize every trial; the initial hero has **four MinGRU layers of width 64**.

The fixed-discount search uses the `gamma1` profile and fresh Protein observations. Earlier runs that tuned gamma are preserved in their original `cycle_NNNN` directories; current runs use `cycle_NNNN_gamma1`. The hero, paragon archive, evaluation opponents, seeds, and 90% promotion rule remain the same. A native resume guard rejects old observations with another discount or an enabled gamma search.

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

The current controller runs in Slurm job **61009** on `g0374`, using **six H200 GPUs, 48 CPUs, and 144 GiB host RAM**. The parallel sweep initially resumed 76 trials from worker step **57232.7**, which finished cleanly; the switch to fixed gamma starts fresh tuner observations under `gamma1`. Pending single-GPU continuation **60747** was cancelled after the six-GPU handoff. The containing compact-worker allocation remains intact. Read [parallel-launch.json](logs/darkchess_paragons/parallel-launch.json), [gamma1-transition.json](logs/darkchess_paragons/gamma1-transition.json), and [status.json](logs/darkchess_paragons/status.json) for the launch and current search; [worker-launch.json](logs/darkchess_paragons/worker-launch.json) preserves the earlier launch record.

Job 61009 uses six-hour allocations and automatically requeues, with no trial or cycle cap. The controller stops dispatching new trials about an hour before the allocation ends and lets all active trials finish. Queue delays may occur. Completed trials and promotions survive preemption; an interrupted trial's PPO optimizer is not restored.

Current output is `logs/darkchess-paragons-61009.out`; batch allocations use `logs/darkchess-paragons-JOB.out`. The log includes one failed qualification attempt caused by an unsupported INI override, fixed before retry 1 passed and resumed training. Current trial logs are under `logs/darkchess_paragons/cycles/cycle_NNNN_gamma1/darkchess/`, weights under `checkpoints/darkchess_paragons/cycle_NNNN_gamma1/darkchess/`, and match details in each checkpoint directory's `paragon_eval.json`. Confirmation reports are stored separately in the cycle's `confirmations/` directory.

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
  DARKCHESS_TRAINER_OUT=build/puffer_darkchess_paragons_gamma1 \
  DARKCHESS_CUDA_TEST_OUT=build/test_darkchess_paragons_gamma1_cuda \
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
  tests.test_paragons tests.test_sweep_job -v

# Inside an allocated GPU job:
python3 scripts/qualify_darkchess_paragons.py --gpus=6

bash scripts/build_constellation.sh
python3 scripts/constellation_darkchess.py
# Follow the current cycle as new heroes are promoted:
python3 scripts/constellation_darkchess.py --watch 30
```

[Open paragon Constellation](reports/darkchess_paragons_constellation.html). This is PufferLib's built-in viewer, exported into an offline HTML file with the current cycle's data. The perf/score axes show the **minimum score across all paragons**. Different opponent pools are kept in separate cycles. Standard PPO hyperparameters are selectable; the custom beta parameters are also present in the exported INI data. Browser assets and their provenance are cached under `.deps/constellation-web`; native rendering additionally needs Raylib and a display.

GPU qualification checks finite-difference entropy gradients and changes to beta during CUDA graph replay on every requested device. It then launches one short trial per GPU and verifies distinct GPU assignments, gamma fixed at 1 in every trial, exact warm-start checkpoint hashes, each trial's logged power-law coefficient, evaluation against every paragon, and draining all active trials after the first target result. The original single-GPU qualification passed 15 PPO updates and 80 neural-opponent games. Earlier game qualification also passed 18,000 differential plies and 200 games against MIT's downloaded official referee.

**Arena submission**

```bash
python3 scripts/submit_darkchess.py CHECKPOINT.bin \
  --config SAVED_RUN.ini --output submissions/candidate.zip
```

Packaging validates model dimensions and finiteness, selects the observation format from the saved configuration, and produces a static x86-64 CPU bot. The ZIP uses an explicit source/runtime allowlist and excludes credentials. Add `--upload --activate` only to publish that candidate to the MIT arena. The team token is read from `FOW_TOKEN` or the ignored `.fow-token` file.

The earlier trial 5 was validated and activated as **Gravel Road version 1**. Its receipt is `submissions/leader_59199_trial5.receipt.json`. The official [rules](https://www.mit.edu/~6.7980/fow/?tab=rules), [submission instructions](https://www.mit.edu/~6.7980/fow/?tab=submit), and [starter referee](https://www.mit.edu/~6.7980/fow/starter/starter.zip) are the game authorities. Historical bot-scored runs and the fixed four-opponent sweep remain in their original log/checkpoint directories.
