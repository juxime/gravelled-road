# Three learners with one shared frozen pool

Branch: `codex/shared-training-league`. State lives in
`logs/shared_league` in this worktree. The previous single-learner job stopped
cleanly at checkpoint `0000002478833664.bin`; its original archive is preserved.

The final paused baseline at 5,599,395,840 worker steps is a mandatory opponent
within the eight-member pool. Its immutable copy matches the final-baseline
opponent in the 2026-10-16 head-to-head trial. The archive entry uses
`mandatory_pool_member=true` and `exclude_from_recent=true`: four recent bots
remain intact, while this baseline occupies one of the four older slots.
Every future pool resample retains it, including promotion qualification.
The current 60/30/10 frozen/mixed/opening training split and frozen-opponent
sampling weights apply. The reconstruction learner holds its exploration
coefficient at 0.001 rather than decaying it further. This per-worker
`entropy_coefficient` setting survives restarts; older workers without the field
retain their power-law schedule. LR remains 0.0009 and reconstruction lambda 0.1.
The native launcher also honors this saved setting for already-running managers.

The workers train separate networks:

| Worker | Auxiliary reconstruction | Live branching |
|---|---:|---:|
| baseline | off | off |
| reconstruction | lambda = 0.1 (initially 1) | off |
| branching | off | 20% fresh / 80% snapshot requests; five points per game, three distinct children per point |

The reconstruction coefficient changed from 1 to 0.1 after 553,648,128 cohort
agent steps. Run `reconstruction_000009` resumes the policy and prediction head
from that saved checkpoint; weights and head hashes were verified and an
immutable transition copy is under `inputs/lambda-transitions`. The optimizer
starts fresh because the native checkpoints contain weights only. The registry
and worker record the parameter change and its step boundary; historical frozen
bots retain their original coefficient metadata. Baseline and branching continued.

Branching now opts into `branching.distinct_first_moves=1`: snapshots are captured
only on the learner's turn, and children try the highest-probability legal moves
not taken by the original trajectory, without replacement. The chosen move is
reset preparation; PPO starts one ply later using both players' saved carries
after observing the snapshot. A setup move that ends the game is discarded and
logged separately. Stage thresholds are unchanged. The
worker selects its own pinned executable so the other learners keep their
existing binaries. See `docs/live-branching.md` for the state and loss boundaries.
The switch occurred at 566,231,040 cohort agent steps, resuming the saved weights
in `branching_000008` with a fresh optimizer (the checkpoint format is weights
only). Both the transition and the prior checkpoint are preserved under
`inputs/branching-transitions`.

At 635,437,056 agent steps, snapshot sampling changes to request 20% fresh,
53.33% middle and 26.67% end starts. Each original game can supply five distinct
eligible positions in total, with three distinct alternative setup moves per
position. The original trajectory, including its original move, still trains.
Unused points that expire release their quota; used memories stay immutable
until PPO completes. Only this worker restarts from its saved weights, with a
fresh optimizer. Actual start fractions are logged separately from targets;
short games, terminal setup moves, cache expiry and eligibility can cause fresh
fallbacks. Qualification still uses full initial-position games. Frozen bot
metadata records the worker's `branching_options` for reproducibility.

The bounded ABBA check used identical saved weights and a fixed pool, with
1,048,576 agent steps per run and full PPO work at learning rate zero. Snapshot
starts increased from 32.01% to 58.46%; mean wall times were 30.04 and 30.08
seconds alongside the other two learners. This is a throughput check, not a
learning-efficiency result. The resumed live learner measured about 56%
snapshot starts after 12.7 million new steps. Larger-cache checks on the next
pool did not establish a benefit, so production retains 2,048 slots per stage.
See `reports/five-snapshots-validation.json` for settings, metrics and limits.

The subsequent sampling revision replaces greedy captures with random spacing.
The first saved position is selected among the first four eligible learner
turns; subsequent captures are 2--4 eligible learner turns apart, with the same
five-position quota. This avoids filling the quota at consecutive early
positions. It remains online and preserves the existing stage filters, cache
capacity, setup moves and recurrent training boundaries. The old 1/1 interval
defaults remain available for reproduction. Worker-specific interval settings
are included in future frozen-bot metadata. Short games may provide fewer
positions; the 80% snapshot request is still a target rather than a guarantee.
The switch is recorded at 1,585,446,912 agent steps; `branching_000010`
restores the latest saved weights with a fresh optimizer. Baseline and
reconstruction retain their running processes. In a short identical-weight,
fixed-pool ABBA check, consecutive captures fell from 100% to zero and the first
capture moved from mean ply 16.89 to 19.47. Snapshot episode starts changed from
44.09% to 41.42%. Runtime was comparable amid shared-GPU variability; this does
not establish improved strength per hour. Settings and raw measurements are in
`reports/spaced-snapshots-validation.json`.

**Uniform-random training opponents are disabled for all three.** Every worker
uses `env.num_bots=0`, `env.random_opponent_percent=0` and the same absolute
`selfplay.external_pool` path. The pool contains only frozen neural policies.
The existing current pool and its 19-bot archive were imported with hash checks;
the frozen weights are copied and immutable. All workers use the original game
and policy profile, with no visible-threat filter. This matches the current
baseline's strong training profile.

Seven candidate checkpoints were evaluated against the same current eight-bot
pool, with 512 complete games per opponent and balanced colors. The current
learner was strongest: 96.704% average score, versus 86.975% for b0018 and
16.5–24.7% for older experiment checkpoints. Both new learners initialize from
that current best policy, SHA256
`480a0c6f58fd06029f99afbda13f78ad4e6e7d146961c7513c595733dd54e3ca`.
The baseline resumes that same saved policy. The reconstruction head starts
fresh. Only weights are available in the existing checkpoint format, so all
three begin fresh optimizers. On preemption, each worker resumes its own latest
saved policy, including its own reconstruction head when applicable.

Every 6,291,456 agent steps, a worker saves its policy. Promotion evaluation runs
only every fourth checkpoint: every 25,165,824 additional agent steps per learner.
The cadence is `evaluation_every_checkpoints=4` in the shared registry (and
`--evaluation-every-checkpoints 4` when preparing a new league). The counter is
saved per worker and survives process restarts. Skipped evaluations still publish
the current pool and prune ordinary recovery checkpoints to the latest two; they
preserve the last real evaluation and add no synthetic chart points. This cadence
change takes effect through the checkpoint hook without restarting learners or
their optimizers. A missing registry setting retains the legacy every-checkpoint
behavior for older experiments.

Qualification plays ordinary initial-position games against the current shared
pool. Branching is never used during qualification. A promotion requires **at
least 90% wins against every
pool opponent**, first over 256 games/opponent, then over 1,024 new games per
opponent with an independent seed. Colors are balanced and draws are not wins.

The pool has the four newest frozen bots and four older bots. Older bots are
randomly sampled, reserving a random older representative of any method missing
from the newest four when one exists. Thus the pool keeps contributions from
all three methods once those methods have qualified frozen bots. Unqualified
models are not inserted just to fill a method quota. The newest opponent keeps
the existing greater training share. Every frozen bot carries its method,
lambda, source checkpoint and qualification-pool version.

Independent learners may evaluate concurrently. A short file lock serializes
the promotion commit. If another learner changes the shared pool during an
evaluation, that obsolete qualification cannot promote a bot; the worker tries
again against the newer pool at its next scheduled evaluation. Atomic pool publication
prevents partial manifests. All three workers read the same manifest at safe
checkpoint boundaries, so a promotion becomes available to every worker within
one checkpoint interval. Native frozen-policy reload resets affected episode
and recurrent state; live snapshots expire at every PPO update.

All three workers share the existing allocation **25859930 on node1804**:
one L40S GPU, 32 GB RAM and eight CPUs. Each learner uses 2,048 agent slots,
8,192-transition minibatches, one rollout buffer and two environment threads.
CUDA graphs are disabled in this shared deployment. Checkpoints occur every
48 rollouts, retaining the same 6,291,456-step interval. Throughput is
shared; this deployment avoids requesting three additional GPUs. The three
initially submitted separate GPU jobs were cancelled.

CPU placement is now explicit: `cpu_cores_per_worker=2` assigns each learner two
disjoint physical cores, retaining the allocated SMT siblings of those cores.
The other two allocated cores remain available for supervision. The worker
manager, trainer and child processes inherit that assignment. The planner
discovers physical package/core IDs from the current allocation; it does not
reuse node-specific CPU numbers after a requeue. Worker and active-run metadata
record each assignment. Before this correction, baseline could use all eight
cores while separately resumed reconstruction and branching steps both used
the same two cores, so their historical throughput comparison was uneven.

Every shared group or individual resume must enter a full eight-CPU step with
`--cpu-bind=none`; the Python worker then applies its own two-core assignment.
These overlapping steps use the existing allocation, not extra CPU/GPU jobs.
A narrow step fails before training rather than silently reintroducing overlap.
The CPU-only resumer uses the full-step launch. Baseline's running manager and
trainer were bound live, preserving its optimizer. Reconstruction and branching
resumed saved weights (including the reconstruction head) with fresh optimizers;
the transition and immutable copies are recorded under `logs/shared_league`.

Initial medians after the correction were about 46k baseline, 47k reconstruction
and 41k branching agent steps/second. These are observational rates on a shared
GPU, not isolated algorithm timings or matched learning budgets. Historical
step totals, optimizer resets and moving opponent pools still differ; use
matched starting weights, a fixed benchmark and explicit future budgets for a
controlled strategy comparison. `reports/equal-cpu-placement.json` records the
transition, actual thread affinities and measurements.

A CPU-only resumer (one CPU and 512 MB, **no GPU**; current ID in `jobs.json`) maintains a
standby step inside that same allocation. Group and worker locks prevent
duplicate training. If the GPU allocation requeues, the resumer waits for it to
run again and restores the learners from their latest individual checkpoints.
The resumer itself requeues on its time-limit warning. Worker failures are
isolated: the supervisor retries only the failed learner, preserving healthy
learners' optimizer state. Two ordinary checkpoints
per learner are retained; the shared frozen archive is retained in full. The old
single-learner state keeps its STOP marker, preventing duplicate training.

## Launch and monitor

Run from `/orcd/home/002/jumeng/gravel-road/experiments/shared-training-league`.
The three learners are already running on the existing GPU. Allocation and
resumer IDs are in `logs/shared_league/jobs.json`.

```bash
cat logs/shared_league/jobs.json
/orcd/home/002/jumeng/gravel-road/.venv/bin/python scripts/darkchess_shared_league.py status \
  --state logs/shared_league
squeue -u jumeng -o '%i %j %T %M %R'

tail -f logs/shared_league/workers/reconstruction/reconstruction_000001.out
/orcd/home/002/jumeng/gravel-road/.venv/bin/tensorboard \
  --logdir logs/shared_league/tensorboard --host 127.0.0.1 --port 6006
```

TensorBoard separates all three methods, including PPO losses, board prediction
loss/recall/occupancy metrics, branch starts/restores/divergence, color exposure,
and per-opponent qualification win rates. Step offsets preserve continuous
plots across process restarts. Pool versions are logged alongside evaluations.

Use the current run filename shown in `workers/METHOD/active.json`; initial
separate jobs stopped before saving and the packed run begins with `000002`.

The new standalone visualization is `logs/shared_league/dashboard.html`, also
mirrored to the Codex visualization directory as `shared-training.html`. It
refreshes every 15 seconds and reads existing logs without running extra games.
It shows live steps, learner throughput, promotion checks, shared pool membership,
reconstruction metrics, branch statistics and Black exposure. Curves break when
the evaluated pool version changes, avoiding comparisons across different opponents.

The hosted Training Lab at https://darkchess-training-lab.juliaxm.chatgpt.site
shows all three learners, their shared opponent pool and each frozen bot's method
and freeze time. `scripts/darkchess_shared_dashboard_feed.py` publishes schema-2
telemetry every 60 seconds from existing logs (about 0.03 CPU seconds per update,
no GPU queries or additional games). Native metric timestamps determine whether
a learner is stale; publishing a fresh snapshot does not imply fresh training.
The service token is accepted as a JSON line on stdin and kept only in memory.
The publisher uses `shared-dashboard-publisher.lock` to prevent duplicates.
The hosted shared feed is stored separately from the retired single-learner feed.

To restart the group manually inside the allocation (only if it is stopped):

```bash
srun --jobid=25859930 --overlap --ntasks=1 --cpus-per-task=8 --cpu-bind=none --mem=32G --gres=gpu:1 \
  bash scripts/darkchess_shared_group.sh \
  /orcd/home/002/jumeng/gravel-road/experiments/shared-training-league/logs/shared_league
```

Per-worker run locks prevent two processes from training the same worker state.
To stop all three at saved checkpoints, create `logs/shared_league/STOP`; to stop one, create
`logs/shared_league/workers/METHOD/STOP`. Removing a STOP marker and resubmitting
resumes its own weights. The old single-learner STOP marker is independent. The
optional per-worker sbatch script is available for future separate allocations;
it is not used by the current packed deployment.

Validation passed 18 focused CPU tests, including concurrent promotions,
obsolete-pool rejection, archive immutability/auxiliary-head copies, missing
method representation, and absence of uniform training opponents. Real CUDA
smoke tests trained all three configurations for one full production-size
rollout, executed their shared-pool evaluation callbacks, and verified their
TensorBoard event streams. The restore path now uses an explicit bounded GPU
copy kernel, and PPO checks CUDA completion errors immediately. Recurrent CUDA
regressions passed with the new copy path: both memories, recorded policy
probabilities/values, finite-difference gradients, version expiry and color
checks. CUDA graph launch errors were observed in the initial packed deployment;
the running configuration uses one buffer per learner and no CUDA graphs.
# Reconstruction pretraining replacement (October 15, 2026)

The branching learner is paused at a durable checkpoint. Its legacy CPU/worker
slot runs the authorized expert-data preparation and six-hour-capped CUDA
imitation phase from `experiments/offline-imitation`. The plan is persisted in
that worker's `pretraining` field, so a new group process after allocation
requeue resumes the phase before launching PPO. The other two learners continue.

On successful completion, the manager backs up the previous branching worker
and weights, copies the selected policy plus `.recon` head, and starts a new
`pretrained_reconstruction` learner in the same slot. Algorithm and slot are
separate: the replacement uses reconstruction lambda 0.1, learning rate 0.0006,
and no trajectory branching. Its PPO counters start fresh and its exploration
schedule continues from the reconstruction initialization. It uses the same
shared pool and 90% promotion rules. Immutable archives identify the new variant
while their `slot` field preserves sampler coverage of the three live workers.

## Persistent worker recovery

The current fresh-Stockfish pretrainer continues until 60% on both held-out and
fresh pre-update move agreement; its former six-hour duration now controls only
the learning-rate decay. The expert check remains evaluation-only. An expert
regression pauses this slot and cannot return a below-target model to PPO.

`scripts/darkchess_worker_supervisor.py` supervises one worker, restores its saved
model and optimizer after unexpected exits, and restarts a pretrainer whose
progress file has not advanced for ten minutes. The normal group launcher now
uses these supervisors after allocation requeue. A separately restarted worker
can use `--daemon` to detach from the interactive session. A supervisor lock and
the worker's run lock prevent duplicate training; a healthy external manager is
left running. Recovery backs off between retries and does not exhaust a small
restart allowance during a temporary configuration or allocation issue.

An expert pause or explicit STOP is respected. The internal `pretraining:ID`
marker permits offline training while preventing premature PPO handoff. Logs
live in each worker's `supervisor.out` and `manager.out`; `supervisor.json`
records the manager PID. Pretraining now records its actual PID and unexpected
exit status instead of leaving an obsolete PPO PID in `worker.json`.

On October 15, a separately launched pretrainer disappeared without an expert
stop result. Its progress had been idle for approximately 25 minutes when found.
It resumed at roughly 1.80 million Stockfish labels under the detached supervisor;
the original baseline and reconstruction process IDs were preserved.
