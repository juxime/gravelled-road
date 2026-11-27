"""Load the original checkpoint and score a short private history on CPU."""

import hashlib
import json
from pathlib import Path

import torch

from darkchess_v2.encoding import (
    ACTION_DIM,
    PrivateObservation,
    encode_observation,
    legal_action_ids,
)
from darkchess_v2.model import Model, ModelConfig


ROOT = Path(__file__).resolve().parent


def read_json(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def verify_sha256(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {path.name}")


def load_model():
    provenance = read_json("provenance.json")
    identity = provenance["checkpoint"]
    checkpoint = ROOT / identity["path"]
    verify_sha256(checkpoint, identity["sha256"])
    for name, expected in provenance["source_files_sha256"].items():
        verify_sha256(ROOT / name, expected)

    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    configuration = read_json("model-config.json")
    if saved["identity"]["config"]["model"] != configuration:
        raise ValueError("Checkpoint and model configuration differ.")
    if saved["iteration"] != identity["iteration"] or (
        saved["curriculum"]["counts"]["selfplay_completed"]
        != identity["completed_training_games"]
    ):
        raise ValueError("Checkpoint counters do not match the provenance.")
    for name, expected in provenance["source_files_sha256"].items():
        if saved["identity"]["source"][Path(name).name] != expected:
            raise ValueError(f"Checkpoint source identity differs: {name}")

    model = Model(ModelConfig(**configuration)).eval()
    model.load_state_dict(saved["model"], strict=True)
    return model, identity


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    model, identity = load_model()
    memory = model.initial_memory(batch=1)
    sampler = torch.Generator().manual_seed(20261126)
    print(
        f"Loaded {identity['completed_training_games']:,}-game checkpoint "
        f"(iteration {identity['iteration']:,}) with strict state matching."
    )
    for event in read_json("examples/private-history.json"):
        observation = PrivateObservation(**event["observation"])
        features = torch.from_numpy(
            encode_observation(
                observation,
                event_kind=event["event_kind"],
                event_move=event["event_move"],
            )
        ).unsqueeze(0)
        action_ids = torch.from_numpy(legal_action_ids(observation.legal_moves)).unsqueeze(0)
        candidates = action_ids if observation.legal_moves else None
        scores, value, next_memory = model(features, memory, action_ids=candidates)
        expected_scores = len(observation.legal_moves) if candidates is not None else ACTION_DIM
        if scores.shape != (1, expected_scores) or value.shape != (1,) or next_memory.shape != memory.shape:
            raise ValueError("Unexpected model output shape.")
        if not all(torch.isfinite(x).all() for x in (scores, value, next_memory)):
            raise ValueError("Non-finite model output.")

        if candidates is not None:
            dense_scores, dense_value, dense_memory = model(features, memory)
            torch.testing.assert_close(scores, dense_scores.gather(1, action_ids))
            torch.testing.assert_close(value, dense_value)
            torch.testing.assert_close(next_memory, dense_memory)
            probabilities = torch.softmax(scores[0], dim=-1)
            selected = torch.multinomial(probabilities, 1, generator=sampler).item()
            print(
                f"Ply {observation.ply}: {expected_scores} available moves, "
                f"sampled {observation.legal_moves[selected]}, value {value.item():.4f}."
            )
        else:
            print(f"Ply {observation.ply}: updated White's memory while Black was to move.")
        memory = next_memory
    print("CPU inference, recurrent history, and candidate scoring verified.")


if __name__ == "__main__":
    main()
