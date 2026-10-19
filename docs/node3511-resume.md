# Resume on node3511

`scripts/darkchess_shared_gpu.sbatch` runs the shared group with one L40S,
four physical CPU cores, and 64 GiB RAM. Submit from this worktree with the
absolute shared state directory as its only argument. Its four-hour request
allows backfill slots of at least 30 minutes and requeues itself before expiry.

For the reconstruction-only league, registry `cpu_worker_methods` is
`["reconstruction", "branching"]`: each gets two disjoint physical cores and
their allocated SMT siblings. The branching slot is independent offline
pretraining; baseline remains paused. The default placement still covers all
three workers unless this explicit override is present. Update the placement
list before enabling another learner.

The fresh-data exclusion ledger exceeded 15 GB (about 200 million contexts).
Its Python dictionary requires substantially more RAM than the file itself.
Do not start that pretrainer in the 16 GiB interactive allocation. The durable
JSONL ledger, model, Adam state, expert reference, and stopping criteria remain
unchanged. Registry `pretraining_startup_seconds=3600` gives its initial ledger
restore more time; after its first fresh progress update the normal 600-second
stall watchdog applies again.

On 2026-10-19, reconstruction resumed from run 26 under interactive allocation
26417238 on node3511. Follow-on batch allocation 26421528 requests enough RAM
for both processes. Both launches reuse existing supervisor and run locks.
Native PPO resumes policy and reconstruction-head weights and the entropy
clock; its optimizer is not stored by the native checkpoint format. Offline
pretraining restores its full model and Adam checkpoint.

The current training configuration is unchanged: LR 0.0009, reconstruction
lambda 0.1, constant entropy coefficient 0.001, and 60/30/10 frozen/mixed/opening
opponent shares. The mixed opponent uses Stockfish for 40% of its own moves;
the opening opponent currently uses its first 17 turns. The mandatory final
baseline remains one of the eight frozen opponents.
