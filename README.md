# Dark Chess V2 pre-feedback policy

This bundle preserves the original learner checkpoint saved at **2,585,986 completed training games**, iteration **70,884**, on November 23, 2026 at 9:20 p.m. Eastern. It is the snapshot captured before the later Stockfish feedback updates. The matching model and private-observation encoder are included byte for byte.

## Verify and run on CPU

Download or clone this branch and open a terminal in the directory containing this README. Use Python 3.11 or another Python version with wheels for the pinned dependencies. On macOS, run `shasum -a 256 -c SHA256SUMS`. On Linux, run `sha256sum -c SHA256SUMS`.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python smoke.py
```

The smoke test loads the checkpoint on CPU with strict parameter matching. It plays through three stored private frames, checks that candidate logits match the corresponding dense logits, and samples from the available moves on White's turns. The sampled moves demonstrate inference. The recorded frames follow a fixed opening sequence. The test was verified with PyTorch 2.8.0 and NumPy 2.0.2 on macOS.

The checkpoint SHA-256 is `592fc80f3455c80ed272afe26cce2a9191f40f4f00c3f075a3a209a1d0f08520`. The `.pt` file is the original PyTorch serialization, including the model, optimizer and random-number generator states. Load it from a trusted checkout after checking its hash. [Checkpoint provenance](provenance.json)

## Architecture

- The encoder represents each private observation as **64 squares × 44 features**. It encodes visible occupancy, fog, player perspective, turn and ply, and any own-move event. The initial standard setup is public.
- Each frame goes through **four edge-aware GATv2 layers**, with width **128** and **eight** attention heads. The edges represent chess movement geometry and visible or unknown squares along rays. A shared GRU cell updates a separate 128-dimensional memory for each square.
- A joint policy head scores the source square, destination square and promotion category. Its dense output has **20,480 slots**. Candidate scoring returns only the requested moves. A separate value head reads an attention-pooled board representation. The network has **1,021,703 trainable parameters**. [Model source](darkchess_v2/model.py) · [Encoder source](darkchess_v2/encoding.py) · [Saved model configuration](model-config.json)

## Use the policy in a game

1. Instantiate `Model(ModelConfig(**saved["identity"]["config"]["model"]))`, load `saved["model"]` with `strict=True`, and call `.eval()`. The example's `load_model()` does this and verifies the file hashes.
2. Keep separate memory for each player and game. Start with `model.initial_memory(batch=1)`. Feed the initial private frame and then a fresh private frame after each ply, including after that player's own move. For an `own` event, pass the player's known move as `event_move`. For an `opponent` event, leave `event_move` unset.
3. Build a `PrivateObservation` from your dark-chess referee. Order squares `a1` through `h8`, with `?` for hidden squares and `.` for visible empty squares. Give only the player to move their available UCI moves. For custom starting positions, set `public_initial_position=False` when encoding.
4. Convert the encoded frame to a float tensor of shape `[1, 64, 44]`. On the player's turn, pass `legal_action_ids(observation.legal_moves)` as a `torch.long` tensor of shape `[1, K]`. The call `model(features, memory, action_ids=ids)` returns candidate logits `[1, K]`, value `[1]`, and next memory `[1, 64, 128]`. Sample from `softmax(logits, dim=-1)` and map the selected index back to the supplied UCI list.
5. On waiting turns, call the model with the new private frame and retain the returned memory. At every event use the returned memory for the next frame. A full game requires a referee that emits the training rules' private observations and available moves and adjudicates king exposure, draws, and other terminal outcomes. [Runnable inference example](smoke.py)
