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
