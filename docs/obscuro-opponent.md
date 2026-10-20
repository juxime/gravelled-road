# Isolated Obscuro opponent

This integrates the independent MIT-licensed `opowell/obscuro-chess`
implementation of Obscuro-style belief search and CFR. It is not the original
paper authors' executable, and these matches do not establish the published
Obscuro system's strength.

Everything runs in this experiment. The shared PPO registry, learner processes,
training pool, offline pretrainer, and playable sites are not modified.
The opponent uses CPU search and its vendored Stockfish 18 lite WASM evaluator;
the frozen recurrent policy also uses CPU inference. No GPU allocation is needed.

## Prepare and run

The dependency and search commits are pinned in
`config/obscuro_experiment.json`. Setup copies the dependency into an isolated
runtime and applies `patches/native-visibility.patch`; the downloaded upstream
checkout remains unchanged. Runtime hashes prevent accidentally running a
different observation model. The workspace's existing Node 22 installation is
used; no npm dependencies are required. The match runner needs the existing
Misty virtual environment's `python-chess` package, not Misty's engine.

```bash
python scripts/setup_obscuro_experiment.py
python -m unittest discover -s tests -p test_obscuro_experiment.py
python scripts/check_obscuro_compatibility.py --samples 1000
python -u scripts/evaluate_obscuro_match.py \
  --weights /absolute/path/to/reconstruction.bin \
  --bot-id your-frozen-checkpoint --output logs/obscuro-match --games 16
```

The runner snapshots the supplied policy and reconstruction sidecar. Its default
budget is 30 minutes, on two physical CPU cores, with a 60-second move watchdog.
Search time does not include a potentially expensive belief update. Initialization
and adapter faults abort the experiment rather than becoming artificial losses.
Only completed color pairs enter the aggregate score. Native rules adjudicate
every game, including repetition, the 50-move rule, and the 10,000-ply limit.

## Rules and information boundary

The worker accepts only a player's fog view, its own last action and resulting
fog view, the ply/color, and the native legal-action mask. It rejects extra
fields, including FENs, full boards, opponent moves, and reconstruction targets.
The standard initial position is public setup. Piece identities are inferred
from that setup and visible history; hidden physical identities are never sent.

Native pawn visibility differs from the upstream implementation: empty diagonal
squares remain hidden, and en passant reveals its victim. The patch changes the
visibility model **and the compiled exact-belief consistency filter** together.
It also rejects double pawn pushes when the intermediate square is dark, even
if another piece sees the destination. Differential tests passed 1,007 positions
and 2,014 player views, including castling, promotions, blockers, and en passant.
A history regression confirms that the actual position remains in the belief
through eight consecutive plies using only each seat's filtered observations.

Search worlds use the native immediate king-exposure loss. The native referee
remains authoritative for all outcomes. Search cannot know the true repetition
history or halfmove clock hidden by the opponent's unseen actions; root metadata
does not disclose those counters. This remains a search-model limitation.

Both the chosen move and its post-move observation update the belief. Forced
moves also update it, and a move cannot be committed twice. Each game has fresh
belief/search state. The reconstruction bot observes every ply, including its
inactive turns, and resets its recurrent state only between games.

## Search configurations

The strong default uses difficulty 100, 48 posterior-weighted worlds, a nominal
2,000 ms search budget, depth-7 Stockfish leaves, and up to one million belief
positions. The deeper evaluator follows the upstream implementation's corrected
depth comparison rather than assuming the paper's depth-1 evaluator is best at
this implementation's much smaller search scale.

The cheap comparison uses `--search-ms 200 --worlds 8 --depth 4`. The budget
also bounds search growth; expensive belief updates can exceed it. Telemetry
records actual latency, CPU time, belief size/resampling, and Stockfish fallback
counters. The setting names do not promise equal playing strength per second.

## Completed paired-color pilot

Both arms started from the same immutable copy of reconstruction at
**21,825,060,864 learner steps**, with the same eight paired game seeds. These
are small matches against one opponent, not an Elo estimate. The two-game
bring-up smoke test against older b0801 is excluded.
The arms initially ran concurrently on the same two CPU cores until the cheap
match finished, so the timings include that contention; this is a practical
pilot rather than a controlled comparison of search settings.

| Obscuro profile | Obscuro W/D/L | White W/D/L | Black W/D/L | Mean move | p95 move | Wall time |
| --- | --- | --- | --- | --- | --- | --- |
| Strong: 2 s / 48 worlds / depth 7 | 14 / 0 / 2 | 7 / 0 / 1 | 7 / 0 / 1 | 2.097 s | 2.365 s | 22.3 min |
| Cheap: 0.2 s / 8 worlds / depth 4 | 8 / 0 / 8 | 4 / 0 / 4 | 4 / 0 / 4 | 0.287 s | 0.403 s | 2.7 min |

There were no failed games and no Stockfish evaluation fallbacks. The strong
arm made 635 decisions, including 88 with a resampled belief; the cheap arm
made 555 decisions, including 48 with resampling. Resampling means the maintained
set is a sample of consistent positions, not exhaustive knowledge of the true
board. Keeping the belief tracker active is not a claim that every sampled
belief contained the actual hidden position.

The stronger configuration is a useful challenging evaluation opponent. The
cheap one is a less costly, competitive sparring candidate. Neither has been
added to live training. Logs, complete move traces, immutable model copies, and
raw summaries are in `logs/obscuro-strong-current` and `logs/obscuro-fast-current`.
