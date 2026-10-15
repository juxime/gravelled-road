# Offline expert-game and Lc0 pretraining

This experiment trains independent copies of baseline and reconstruction. It
does not replace live learners or change their pool. Reconstruction retains
its existing auxiliary coefficient, λ=0.1. The project retains its current
terminal rules; no live human matches are used.

## Data and information boundaries

`scripts/pretrain_darkchess.py prepare` imports exported PGNs, replays them using
the actual C environment, and creates two observation sequences per game, one
per color. Each sequence includes the inactive turns too, as production's RNN
does. Nonstandard starting positions are skipped because their prior observation
history is absent. Replay stops at our native terminal condition; an immediate
losing move under our rules is excluded as an imitation target.

The initial fixture comes from the Obscuro paper's released match against the
then top-ranked fog player:

- Paper: https://arxiv.org/html/2506.01242v2
- Published game export: https://lichess.org/study/sja93Uc0.pgn

The export has 23 chapters. Three continuation chapters start midgame and are
excluded; 20 full-start games remain, containing 1,350 plies. The labels include
both expert human moves and Obscuro moves, not only human decisions. Results
marked `*` in the study are not used as outcome targets.

Lc0 v0.32.1 sees the true standard-chess position and its full move history. A
single-node query supplies its policy's suggested move, restricted to moves that
are legal in both the native environment and standard chess. Checkmated,
unsupported, or otherwise invalid engine positions are skipped. This is a cheap
policy teacher, not deep Lc0 search. The CPU Eigen backend uses one thread and
the bundled official `791556.pb.gz` network; no teacher GPU is used. The network
SHA-256 is `b1c7047582a8ad37620849bf328935cb46f2ccbbecb7f2696c30c6b913ed690d`.

Teacher queries are sampled across the games before labeling and cached by
engine/network hashes, backend, search budget, position, and history. Both
learners share exactly the same 1,024 cached suggestions; generation took about
18 seconds. Full positions stay in the teacher cache. Student inputs are the
native **899-value fog observation only**. Board truth supplies reconstruction
targets separately, and is never concatenated with RNN inputs.

Entire matches, their two colors, and any split chapters stay together in the
training or validation fold. Four of the 20 matches are held out. This is a
small pipeline/transfer pilot, not a large expert dataset. Chess.com's normal
public game API does not document fog archives; larger downloads should use a
supported variant export or a verified data source rather than assuming normal
monthly archives contain fog games.

## Recurrent imitation

The CPU PyTorch model implements the same bias-free encoder, decoder, and highway
MinGRU as the native trainer. It reads and writes the native `.bin` format and
the existing `.bin.recon` sidecar. Tests compare forward outputs with the native
CPU implementation and verify exact checkpoint round trips.

The default policy loss is an equal mixture of cross-entropy against cached Lc0
moves and the expert-game moves, each over native legal actions. `--targets
teacher` or `--targets human` selects either objective separately. Neither
objective is inserted into PPO's importance-ratio loss: imitation is a separate
offline phase. All recurrent layers receive gradients. State carries through
the complete game, with truncated backpropagation at 32-frame boundaries and
fresh states at the beginning of each game/color sequence. The value decoder
row remains unchanged, although shared-RNN changes can alter its predictions.

The first two pilots used **32 optimizer updates**, Adam, learning rate
**0.0006 decaying to 0.0001**, and gradient-norm clipping at 1.5. Reconstruction
adds hidden-square board cross-entropy at λ=0.1. Policy loss, reconstruction
loss, hidden-piece recall, occupancy accuracy, move accuracy, and optional
reference-policy KL are recorded. A policy anchor and KL limit can be enabled
with `--anchor-coefficient` and `--max-kl`; they default to zero because this
experiment explicitly allows an initial performance drop followed by PPO
recovery.

The initial imitation pilots improved held-out cross-entropy but sharply reduced
play strength against the fixed pool:

| Learner | Before imitation | After imitation |
| --- | ---: | ---: |
| Baseline | 95.21% | 8.11% |
| Reconstruction | 97.22% | 8.45% |

Each score uses 2,048 games, equally divided between White and Black. These
models were retained as isolated experiment artifacts. Live learners were not
replaced. Improvement in supervised loss is not evidence of stronger play.

## Matched PPO recovery

`scripts/recover_darkchess_imitation.py` compares four arms:

1. Original baseline checkpoint + PPO.
2. Pretrained baseline checkpoint + PPO.
3. Original reconstruction checkpoint + PPO.
4. Pretrained reconstruction checkpoint + PPO.

Each arm receives 4,194,304 agent steps, learning rate 0.0006, the same training
seed, the same fixed eight neural opponents, and balanced-color evaluation.
Fresh optimizers and new games are used for all arms; recurrent carry across
rollouts is preserved. Each method's exploration schedule continues at its
starting checkpoint's recorded epoch. Reconstruction keeps λ=0.1. There are no
uniform-random opponents, promotions, teacher engine calls, or live state writes
in recovery. One arm runs at a time on the allocation's two spare physical cores
and existing GPU, under a 12-minute cap. The comparison tests whether the
pretraining plus equal PPO continuation is better than PPO alone.

Recovery completed all four arms in 531.7 seconds (8.9 minutes), sharing the
existing GPU with the live learners. The same fixed-pool evaluation gives:

| Learner | Before imitation | After imitation | Imitation + 4.2M PPO steps | Original + 4.2M PPO steps |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 95.21% | 8.11% | 43.46% | 100.00% |
| Reconstruction | 97.22% | 8.45% | 50.05% | 99.41% |

Both pretrained copies recovered partway, but remained substantially weaker
than their matched PPO-only controls. This pilot provides no evidence of a
training-efficiency benefit from aggressive mixed imitation at these mature
checkpoints. No experimental checkpoint was deployed to production.

The generated experiment's `recovery/results.json` contains the final scores
and metrics. All results are a single-seed short pilot. The controls nearly
saturate this fixed pool, so it is not a broad measure of playing strength.
A larger dataset, different teacher budget, human-only imitation, or fresh-network pretraining
requires its own matched test; the combined pilot cannot identify which
component caused any improvement or regression.

## Running the experiment

Use the isolated CPU environment, not the production training environment:

```sh
../../.deps/offline-imitation-venv/bin/python scripts/pretrain_darkchess.py prepare \
  --pgn /path/to/exported-games.pgn --folder logs/new-pilot/dataset \
  --engine /path/to/lc0 --network /path/to/network.pb.gz \
  --backend eigen --nodes 1 --max-labels 1024 --seconds 180

../../.deps/offline-imitation-venv/bin/python scripts/pretrain_darkchess.py train \
  --dataset logs/new-pilot/dataset --weights /path/to/frozen-baseline.bin \
  --output logs/new-pilot/baseline --targets mixed \
  --learning-rate .0006 --final-learning-rate .0001 --updates 32
```

For reconstruction, pass its own frozen `.bin` with adjacent `.bin.recon` and add
`--reconstruction`. Each arm requires a new output directory. `protocol.json`,
`progress.json`, and `result.json` record inputs and outcomes. `best.bin` selects
held-out imitation loss (and the KL limit when enabled); always evaluate play
strength separately before considering deployment.

The completed pilot is saved under `logs/lc0_pilot_20261015`. Its `report.json`
combines the before/after/recovery scores, and `inputs/expert-games.pgn` preserves
the source export. Recovery requires the resume-capable native trainer and its
matching configuration from the shared-training worktree:

```sh
../../.venv/bin/python scripts/recover_darkchess_imitation.py \
  --experiment logs/lc0_pilot_20261015 \
  --ppo-protocol ../shared-training-league/logs/shared_lr_20261015/protocol.json \
  --trainer ../shared-training-league/build/puffer_lr_resume \
  --ppo-root ../shared-training-league --steps 4194304 --max-seconds 720
```

The recovery runner records immutable inputs and skips completed arms when
invoked again with the same protocol.

## Expanded expert reconstruction run (October 15)

The user requested a larger GPU pretraining phase followed by replacing the
branching learner. Branching was paused at its next durable checkpoint; baseline
and the original reconstruction learner continue. The new learner starts from a
separate copy of the current reconstruction checkpoint, including its auxiliary
head and recorded entropy epoch. Its loss is exactly 50% mean expert-move CE +
50% mean Lc0-move CE + 0.1 hidden-board CE. Updates require labels from both
imitation sources. No full-board fields enter the student forward pass.

The larger public corpus is the released Chess.com fog archive in
[opowell/obscuro-chess](https://github.com/opowell/obscuro-chess/blob/3d41b35eb8100aa06acd993fe5bbbf9357cd538d/fow-crawl-2026-08-06T17-38-19-279Z.json).
The source export contains 3,156 records, of which 3,152 have move lists. The
experiment stores its exact source and SHA-256, rather than relying on the
moving repository branch. The duplicate export in battle-simulator was checked
and is the same corpus, so it adds no games. Direct Chess.com client/archive
access returned HTTP 403 in this environment; no larger distinct verified
collection has been obtained.

After the user's request for more data, the original 2200-only filter was
expanded to the archive's documented top-20 usernames plus any other seat rated
at least 2200. Historical ratings of those named players can be below 2200.
Only these seats supply human targets. Both seats supply cached Lc0 targets;
weaker opponents' recorded choices are not imitated. Replaying native-rule
prefixes gives:

| Quantity | Count |
| --- | ---: |
| Selected distinct game IDs | 2,978 |
| Native-compatible plies / Lc0 label opportunities | 170,937 |
| Expert-human move targets | 100,145 |
| Distinct teacher contexts (position and full history) | 155,180 |
| Games ending before the archive's end under our native rule | 1,851 |

These are audited opportunities, not a claim that label generation has already
finished. The original pilot had 1,024 teacher targets. Queries remain cheap
single-node Lc0 policy suggestions, not deep searches. The cache is reused for
duplicate contexts and interrupted preparation. Fog SAN is resolved against
native moves; trailing resignation/time-out glyphs are removed, while malformed
middle tokens are counted and stop the trajectory. Both colors of a game stay
in the same held-out fold (20% of games).

The isolated CUDA PyTorch environment trains the same 512-wide, four-layer
MinGRU with 16 complete game/color sequences per batch, truncated backpropagation
through 32-frame chunks, and recurrent carry between chunks. Adam starts at
0.0006 and decays to 0.0001. The phase is capped at six hours of GPU pretraining
or 50,000 optimizer updates. Every 500 updates it validates on held-out games;
eight checks without a 0.001 CE improvement stop it earlier. The best held-out
policy-loss checkpoint is selected. This criterion does not guarantee stronger
play; the user explicitly authorized an initial strength drop followed by PPO.

The cap applies after CPU label preparation. All computation stays within the
existing allocation, using the paused worker's two physical CPU cores. CUDA
allocations are limited to 20% of GPU memory. `resume.pt` saves optimizer state,
weights, progress and elapsed training time so a requeued allocation can resume.
The source value decoder row is preserved during imitation; shared features can
still change its predictions.

The shared manager holds a persisted pretraining plan in the legacy `branching`
slot. It prepares data, runs GPU imitation, verifies and copies the resulting
policy/head, backs up the paused branching worker and weights, then switches
that slot to `algorithm=reconstruction`, `variant=pretrained_reconstruction`.
This is a separate third learner; the original reconstruction worker is untouched.
Its PPO learning rate is 0.0006 and reconstruction lambda is 0.1, with branching
disabled. Normal 90% qualification and the shared four-recent/four-older pool
continue. Frozen models record both their variant and CPU slot so pool coverage
does not mistake the replacement for a missing worker.

Artifacts are under `logs/expert_reconstruction_20261015`: `corpus-audit.json`,
`transition-plan.json`, `dataset-expanded/progress.json`, and, once training
starts, `pretraining/progress.json` and `pretraining/result.json`. The source and
starting weights are pinned under `inputs/`. Targeted tests cover expert-seat
filtering, two-sided teacher labeling, the 50/50 loss, recurrent gradients and a
checkpoint-preserving handoff. A real two-update CUDA imitation run and a native
131,072-step reconstruction PPO continuation both passed.
