#!/usr/bin/python3
"""Widen a MinGRU policy while preserving its initial recurrent outputs."""
import argparse
from array import array
import hashlib
import json
import math
import os
from pathlib import Path
import random


def widen(source, output, hidden, layers, new_hidden, seed=73):
    source, output = Path(source), Path(output)
    if hidden < 8 or hidden % 8 or new_hidden < hidden or new_hidden % 8 or layers < 1:
        raise ValueError("Widening requires aligned positive dimensions and cannot shrink a policy")
    old = array("f")
    old.frombytes(source.read_bytes())
    inputs, outputs = 899, 4674
    old_count = hidden * (inputs + outputs) + layers * 3 * hidden * hidden
    if len(old) != old_count or not all(math.isfinite(x) for x in old):
        raise ValueError("Expected finite weights for an 899-input policy of the specified shape")
    count = new_hidden * (inputs + outputs) + layers * 3 * new_hidden * new_hidden
    identity = {"source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "hidden": new_hidden, "source_hidden": hidden, "layers": layers,
                "parameters": count, "observation_size": inputs, "seed": seed,
                "method": "preserve_old_features_add_independent_features"}
    metadata = output.with_suffix(output.suffix + ".json")
    if output.exists() and metadata.exists():
        saved = json.loads(metadata.read_text())
        if any(saved.get(key) != value for key, value in identity.items()):
            raise ValueError("Refusing to replace a different widened checkpoint")
        if output.stat().st_size != count * 4 or hashlib.sha256(output.read_bytes()).hexdigest() != saved.get("weights_sha256"):
            raise ValueError("Cached widened checkpoint changed")
        return saved
    weights = array("f", [0]) * count
    rng = random.Random(seed)
    encoder_scale, recurrent_scale = math.sqrt(2 / inputs), math.sqrt(1 / new_hidden)
    encoder_end = hidden * inputs
    weights[:encoder_end] = old[:encoder_end]
    # New features get independent initialization. Existing features ignore
    # them initially, and new decoder columns start at zero. Decoder gradients
    # can immediately connect the new features to the policy/value outputs.
    for row in range(hidden, new_hidden):
        weights[row*inputs:(row+1)*inputs] = array("f", (
            rng.gauss(0, encoder_scale) for _ in range(inputs)))
    decoder = new_hidden * inputs
    for row in range(outputs):
        weights[decoder+row*new_hidden:decoder+row*new_hidden+hidden] = old[
            encoder_end+row*hidden:encoder_end+(row+1)*hidden]
    old_recurrent = hidden * (inputs + outputs)
    new_recurrent = new_hidden * (inputs + outputs)
    for layer in range(layers):
        for gate in range(3):
            for row in range(new_hidden):
                target = new_recurrent + (layer*3*new_hidden + gate*new_hidden + row)*new_hidden
                if row < hidden:
                    start = old_recurrent + (layer*3*hidden + gate*hidden + row)*hidden
                    weights[target:target+hidden] = old[start:start+hidden]
                else:
                    weights[target:target+new_hidden] = array("f", (
                        rng.gauss(0, recurrent_scale) for _ in range(new_hidden)))
    data = weights.tobytes()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        if output.read_bytes() != data:
            raise ValueError("Refusing to replace a different widened checkpoint")
    else:
        temporary = output.with_name(output.name + f".tmp.{os.getpid()}")
        with temporary.open("wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.chmod(0o444)
        temporary.replace(output)
    result = dict(identity, weights_sha256=hashlib.sha256(data).hexdigest())
    temporary = metadata.with_name(metadata.name + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(metadata)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--hidden", type=int, required=True)
    parser.add_argument("--layers", type=int, required=True)
    parser.add_argument("--new-hidden", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(widen(args.source, args.output, args.hidden, args.layers, args.new_hidden)))
