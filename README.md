**PufferLib: Darkchess self-play and paragon cycles**

This is a Git-backed fork of [PufferAI/PufferLib](https://github.com/PufferAI/PufferLib), based on upstream commit `6ffa5b10dbbbe4d1e8288367c7d9d3acd3bad4a2` on `5.0`. The local branch is `darkchess/paragon-cycles`; the `upstream` remote retains PufferLib's history. [UPSTREAM.json](UPSTREAM.json) records the source provenance. Generated models, logs, reports, dependencies, and arena credentials are excluded from Git.

The native C environment implements MIT fog-of-war chess, using PufferLib's CUDA PPO/MinGRU trainer and Protein hyperparameter tuner. The current run uses **iterative paragon cycles**:

1. Start each trial from the latest hero's weights, with a fresh optimizer and recurrent memories. Train through self-play against the current policy and historical checkpoints from that trial, initially including the hero.
2. Evaluate the candidate against **every archived paragon**, including the latest hero: 256 games per opponent, split equally between colors. Protein maximizes the **minimum** opponent score.
3. Once every tuning matchup scores at least **90%**, stop that sweep segment and run a separate confirmation: **2,048 games per opponent**, balanced colors, with a fresh seed.
4. If every confirmation matchup also reaches 90%, preserve the model as a new paragon, designate it as the hero, and start a fresh tuning cycle against the expanded archive. No paragon is removed.

The game score is `(wins + 0.5 * draws) / games`. A high average cannot compensate for an opponent below the threshold. Failed confirmations are recorded and tuning continues against the same pool. Evaluation processes opponents in batches of eight, so the archive can grow beyond eight policies. Each policy receives only its own fogged observations and has independent recurrent memory.

The registry is [logs/darkchess_paragons/registry.json](logs/darkchess_paragons/registry.json). Its writes are atomic, archived weights are hashed and read-only, and every cycle has a separate opponent identity, logs, and tuning history. Resume checks reject results from another pool, parent hero, observation format, entropy schedule, or search space. Promotion is local; arena uploads remain explicit.

**Entropy schedule and network inputs**

The training coefficient is:

```text
beta(epoch) = beta0 / (1 + epoch)^beta_alpha
```

An epoch is one PPO rollout/update, numbered from zero in each trial. The coefficient is a device scalar updated outside CUDA graph capture, and the PPO loss applies `beta * KL(policy || uniform_legal)`. It is neither sampled per game nor passed into the policy.

The tuner searches six parameters: training budget (10–50 million agent steps), learning rate (`3e-5`–`0.003`), discount (`0.97`–`0.9999`), GAE lambda (`0.8`–`0.98`), `beta0` (`1e-4`–`0.1`, logarithmic), and `beta_alpha` (`0`–`1.5`). The initial defaults are `beta0=0.02`, `beta_alpha=0.5`. Width and layer count stay equal to the hero's architecture so its weights can initialize every trial; the initial hero has **four MinGRU layers of width 64**.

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

The new controller started on **compact-worker-1**, Slurm step **57232.7** on `g0374`, at 02:13 UTC on October 13. It uses one H200, eight CPUs, and 24 GiB host RAM. Continuation job **60747** depends on the end of allocation 57232, preventing simultaneous sweeps. The old fixed-pool step stopped cleanly, and its queued continuation 59915 was cancelled. Read [worker-launch.json](logs/darkchess_paragons/worker-launch.json) and [status.json](logs/darkchess_paragons/status.json) for the current allocation and cycle.

The worker allocation ends at 19:32 UTC on October 13; the controller drains about 15 minutes earlier. It never requeues the containing worker allocation. After that allocation ends, job 60747 continues within six-hour allocations and automatically requeues, with no trial or cycle cap. Queue delays may occur. Completed trials and promotions survive preemption; an interrupted trial's PPO optimizer is not restored.

Current output is `logs/darkchess-paragons-worker-57232.out`; subsequent batch allocations use `logs/darkchess-paragons-JOB.out`. Trial logs are under `logs/darkchess_paragons/cycles/cycle_NNNN/darkchess/`, weights under `checkpoints/darkchess_paragons/cycle_NNNN/darkchess/`, and match details in each checkpoint directory's `paragon_eval.json`. Confirmation reports are stored separately in the cycle's `confirmations/` directory.

```bash
# Finish the current trial and stop future work:
touch logs/darkchess_paragons/STOP

# Stop this worker step and its queued continuation immediately,
# while preserving the containing worker allocation:
scancel 57232.7 60747
```

**Build and run**

CUDA 12.8, a host C++ compiler, and NCCL are required for training. The CPU arena runtime needs only a C compiler. The headless build does not require graphics libraries.

```bash
bash scripts/build_darkchess.sh cpu

# NCCL_HOME contains include/nccl.h and lib/libnccl.so.2.
NCCL_HOME=/path/to/nccl \
  DARKCHESS_TRAINER_OUT=build/puffer_darkchess_paragons \
  DARKCHESS_CUDA_TEST_OUT=build/test_darkchess_paragons_cuda \
  bash scripts/build_darkchess.sh cuda

python3 scripts/darkchess_paragons.py verify

# After the current run has stopped, and after intentionally removing STOP:
bash scripts/launch_darkchess_paragons.sh
```

The current workspace can also find NCCL through `.deps/nccl/nvidia/nccl`. `NVCC_ARCH` defaults to `sm_90` for H200; override it on other devices. The controller and match wrapper use Python's standard library. An initial archive can be bootstrapped from an existing four-opponent league with `python3 scripts/darkchess_paragons.py bootstrap --old-league PATH --candidate SAVED_RUN.ini`. The candidate is confirmed before promotion. Keep the registry, logs, and model directories together when moving the run.

**Validation and visualization**

The focused suite covers game rules and fog visibility, recurrent protocol behavior, legal masks, learner-only minibatches, entropy decay, mixed observation formats, checkpoint conversion, archive growth beyond eight models, per-opponent promotion, automatic cycle restarts, incompatible-history rejection, and Slurm stop/requeue behavior.

```bash
# With requirements-test.txt installed in a Python environment:
.venv/bin/python -m unittest tests.test_darkchess tests.test_darkchess_league \
  tests.test_paragons tests.test_sweep_job -v

# Inside an allocated GPU job:
python3 scripts/qualify_darkchess_paragons.py

bash scripts/build_constellation.sh
python3 scripts/constellation_darkchess.py
# Follow the current cycle as new heroes are promoted:
python3 scripts/constellation_darkchess.py --watch 30
```

[Open paragon Constellation](reports/darkchess_paragons_constellation.html). This is PufferLib's built-in viewer, exported into an offline HTML file with the current cycle's data. The perf/score axes show the **minimum score across all paragons**. Different opponent pools are kept in separate cycles. Standard PPO hyperparameters are selectable; the custom beta parameters are also present in the exported INI data. Browser assets and their provenance are cached under `.deps/constellation-web`; native rendering additionally needs Raylib and a display.

GPU qualification checks finite-difference entropy gradients, changes to beta during CUDA graph replay, an exact warm-start checkpoint hash, the logged power-law coefficient, evaluation against every paragon, and stopping an unlimited sweep after its target is reached. The initial new qualification passed 15 PPO updates and 80 neural-opponent games. Earlier game qualification also passed 18,000 differential plies and 200 games against MIT's downloaded official referee.

**Arena submission**

```bash
python3 scripts/submit_darkchess.py CHECKPOINT.bin \
  --config SAVED_RUN.ini --output submissions/candidate.zip
```

Packaging validates model dimensions and finiteness, selects the observation format from the saved configuration, and produces a static x86-64 CPU bot. The ZIP uses an explicit source/runtime allowlist and excludes credentials. Add `--upload --activate` only to publish that candidate to the MIT arena. The team token is read from `FOW_TOKEN` or the ignored `.fow-token` file.

The earlier trial 5 was validated and activated as **Gravel Road version 1**. Its receipt is `submissions/leader_59199_trial5.receipt.json`. The official [rules](https://www.mit.edu/~6.7980/fow/?tab=rules), [submission instructions](https://www.mit.edu/~6.7980/fow/?tab=submit), and [starter referee](https://www.mit.edu/~6.7980/fow/starter/starter.zip) are the game authorities. Historical bot-scored runs and the fixed four-opponent sweep remain in their original log/checkpoint directories.
