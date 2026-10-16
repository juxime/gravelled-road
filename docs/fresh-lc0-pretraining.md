# Fresh Lc0 continuation

The third learner continues from its latest saved PPO policy and reconstruction
head. The baseline and original reconstruction learner are unaffected.

Each training game starts at the initial position. Lc0's `policyhead` mode labels
each position with its highest-probability move using one full-information
network evaluation, without tree search. Executed moves follow that
recommendation except for 35% uniform exploration during the first 16 plies and
15% thereafter. Games stop at the native terminal, a standard terminal, or 192
plies. The teacher is a cheap move teacher, not a deep-search oracle.

Only native fog observations reach the recurrent student. The full sequence is
retained for memory, including opening burn-in. Both perspectives train with
32-step truncated BPTT, carrying hidden states between chunks. The objective is
Lc0 move cross-entropy plus 0.1 times hidden-board reconstruction cross-entropy.
True boards are targets only; board gradients reach the shared RNN. The value
decoder row is preserved.

A durable full-history-plus-FEN ledger masks all policy and board losses on
contexts from the prior corpus, from held-out generated games, and from earlier
training batches. Each new batch receives one optimization pass and is then
discarded. A restart may abandon an unfinished batch but never replays its
reserved contexts. This prevents fixed-dataset epochs; different hidden states
can still produce indistinguishable fog histories, which is unavoidable.

The expert dataset is evaluation-only. Its existing held-out fold contains 588
games and 20,956 strong-player move labels. No human targets or expert
trajectories enter training. Evaluate all these expert labels at the start and
after approximately 2,048 new generated contexts (at complete-batch boundaries).
Stop after two successive checks with either:

- Expert top-1 accuracy more than 2 absolute percentage points below the start.
- Expert move cross-entropy more than 10% above the starting value.

Select the lowest held-out Lc0 CE checkpoint among checks that pass both expert
limits; the original checkpoint is eligible. If the guard fires, do not deploy
the deteriorated final checkpoint. Return the selected safe checkpoint to PPO
in the same league slot, preserving accumulated PPO steps and exploration phase.
The expert fold is a consistency and checkpoint-selection set, not an untouched
final test set.

Also maintain 16 independent generated validation games that never train, and
report rolling accuracy on new batches **before** optimizing them. The 80%
target requires both fresh-batch and generated held-out top-1 Lc0 agreement to
reach 80%, with at least 2,048 rolling fresh labels and a passing expert check.
It is a target, not a guarantee or a win-rate claim: a partially observed student
may not be able to recover an arbitrary full-information teacher choice.

The continuation is bounded by six hours including generation and evaluation.
Adam begins at 0.0006 and decays toward 0.0001 over that time. Existing GPU and
the third slot's two CPU cores are reused. Resume files, source hashes, the
ledger, guard baseline, validation games, optimizer and progress are durable.
No raw training trajectory archive grows on disk.

## Acceleration on the existing allocation

The initial teacher used Eigen on CPU. The continuation can use a separately
built CUDA Lc0 binary through `--accelerated-engine` and `--teacher-backend cuda`.
The original CPU binary stays in the semantic protocol as the reference teacher;
`execution.jsonl` records the actual executable hash and execution settings.
GPU buffers are restricted to one position, matching the UCI request size.
Teacher and learner retain float32 arithmetic. The sampled backend check agreed
on all 128 moves; float16 changed three moves and was not selected.

Expert evaluation sorts independent sequences by length to reduce padding and
uses batches of 64. Every expert label and the complete recurrent history remain
in the check; the check cadence and regression thresholds are unchanged.

Under the two live PPO learners, the teacher benchmark improved from 2.20 to
0.98 seconds for 128 positions. Full expert evaluation improved from 8.86 to
1.84 seconds, with identical top-1 accuracy and CE differing by less than 1e-8.
These are component timings; overall throughput is measured from subsequent
complete live checks. Progress also reports generation, fresh evaluation,
training, validation and checkpoint time separately.

The execution upgrade resumes the existing optimizer, data exclusion ledger,
expert baseline, held-out games and elapsed six-hour budget. It does not restart
the experiment or allocate another GPU. A pre-upgrade resume backup is retained.

## Shallow Stockfish continuation

`--teacher stockfish --teacher-depth 2 --teacher-nodes 128 --engine PATH`
selects a persistent CPU Stockfish 8 UCI teacher. It runs at full skill (20),
with one thread, a 1 MB hash table and no minimum thinking delay. This differs
from the deliberately weakened engine opponent used for PPO sparring. The
Lc0 backend remains available and is still the default for old commands.

The Stockfish phase starts from the last Lc0 model and Adam state. It inherits
the entire novelty ledger, expert reference, guard counters, global learning
rate schedule and elapsed six-hour budget. Teacher-specific accuracy, rolling
fresh accuracy and best-checkpoint selection begin a new phase: Stockfish
agreement cannot be compared directly with Lc0 agreement. Sixteen new generated
Stockfish validation games are excluded from training. The old Lc0 validation
games are retained as an additional evaluation-only anchor through
`--lc0-validation`. Expert games, labels, cadence and stopping thresholds are
unchanged. The 80% goal now refers to agreement with the selected teacher.

The same native fog inputs, carried recurrent state, one-pass batches and
teacher CE + 0.1 * hidden-board CE are used. All teacher choices must also be
legal under the native referee. Native terminals end data generation; standard
chess terminals additionally end a trajectory where a standard engine cannot
continue. This does not change the PPO game's rules.

On 256 representative positions, Stockfish depth 2 / 128 nodes produced about
2,517 labels/second, versus approximately 130 for CUDA Lc0. This is an engine
component benchmark, not an end-to-end speed claim. The initial live Stockfish
phase processed approximately 340 unique supervised positions/second including
generation, optimization and unchanged expert checks; the previous Lc0 phase
processed approximately 100. A 20-second GPU smoke test covered recurrent
optimization, reconstruction, validation, native export and checkpointing.

Stockfish comes from the official `sf_8` source release, archive SHA-256
`e2b77d801d8837c22c2391b8cae08622c1434a2bb5947ddb08b081e1ad35c76c`.
The source and GPLv3 license are retained alongside the local binary. Protocol
and execution files record its binary hash and search settings.

## Accuracy-gated continuation

The live run now uses `--target-accuracy .6 --continue-until-target`. Its former
six-hour limit is retained only as the learning-rate decay duration: fresh-data
training continues past it until both generated held-out agreement and rolling
agreement on at least 2,048 fresh, pre-update labels reach 60%. The doubled
0.0012-to-0.0002 schedule and its elapsed clock are preserved; after six hours
the rate stays at 0.0002. Existing checkpoints, Adam state, exclusion ledger,
validation sets and expert baseline survive the transition. No extra GPU is
allocated. The existing job/resumer infrastructure resumes from these artifacts.

A qualifying model is exported separately from the best-CE model, because the
model with the lowest cross-entropy may have lower top-1 accuracy. The shared
PPO manager independently checks both selected-model accuracy measurements,
minimum fresh sample count and expert consistency before accepting the model.
An expert-regression stop pauses this learner for review and leaves it out of
PPO; the other learners continue. The expert dataset remains evaluation-only,
with the same check frequency, reference and two-warning stopping thresholds.
The 60% goal is a required handoff condition, not a guarantee that a fogged
student can match a full-information teacher that accurately.

## Recurrent execution acceleration (October 16)

The student now projects all timesteps together within each recurrent layer.
The hidden-state update still runs in temporal order, with the same MinGRU
equations, highway connection, carried states and 32-frame truncated BPTT.
Inputs, targets, loss weights, batch composition and optimizer steps are
unchanged. An independent stepwise reference checks outputs, incoming-state
gradients, observation gradients and every parameter gradient. Native-network
equivalence and chunked-state tests also pass. Execution remains IEEE float32;
the tested TF32 mode did not improve this workload and was not enabled.

Evaluation accumulates losses and counts on the GPU and transfers final totals
together, avoiding repeated synchronization and duplicate loss computation.
All 20,956 held-out expert labels and both generated validation sets still run
at the original cadence, against the original expert reference and thresholds.
Padding and ignored labels contribute no loss or metric count; invalid targets
still fail validation. Checkpoints now save at every validation check and on
exit, rather than additionally writing the 72 MB model/Adam state after every
eight-game batch. A preemption can discard work since the last check; reserved
contexts remain excluded from later optimization.

On the shared L40S, the first controlled optimization benchmark measured
54–57 ms per 32-frame chunk for the stepwise implementation, versus 15–19 ms
for batched projections. Expert top-1 accuracy was identical and expert CE
differed by less than 3e-8. A subsequent full-fold evaluation benchmark with
device-side metric accumulation measured about 0.29 seconds. Component timings
vary with concurrent PPO; the execution-upgrade artifacts retain the complete
before/after live throughput windows separately from these timings.

The deployed live run increased from 517.5 fresh labels/second over a 361-second
window to 956.9 over a 149-second window, approximately 1.85 times the throughput
on the same allocation. Both windows include generation, training, complete
checks and checkpointing. This is a short live comparison under concurrent PPO,
not a fixed-workload hardware benchmark. Data generation now accounts for about
59% of the measured interval. The expert guard recorded zero bad checks.

The deployed upgrade resumes the same model, Adam state, elapsed schedule,
novelty ledger, validation sets, expert baseline and guard counter. The prior
resume file and benchmark results are kept under
`pretraining-stockfish/execution-upgrades/batched-fp32-20261016T144145Z`.
Execution metadata and pinned source hashes record the change; the semantic
protocol and the separate live PPO learner are unaffected by this optimization.
