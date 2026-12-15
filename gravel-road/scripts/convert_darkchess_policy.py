#!/usr/bin/python3
"""Fold a legacy policy's fixed beta inputs into its constant input column."""
import argparse
from array import array
import hashlib
import math
import os
from pathlib import Path
import struct
import tempfile


def fp32(value):
    return struct.unpack("f", struct.pack("f", value))[0]


def convert(source, output, hidden, layers, coefficient=0.001):
    source, output = Path(source), Path(output)
    if hidden < 8 or hidden % 8 or layers < 1 or coefficient <= 0 or not math.isfinite(coefficient):
        raise ValueError("Invalid architecture or legacy conditioning")
    values = array("f")
    values.frombytes(source.read_bytes())
    tail = 4674 * hidden + layers * 3 * hidden * hidden
    if not all(math.isfinite(x) for x in values):
        raise ValueError("Nonfinite model weights")
    if len(values) == 899 * hidden + tail:
        converted = values
    elif len(values) == 901 * hidden + tail:
        converted = array("f")
        beta, log_beta = fp32(coefficient), fp32(math.log(fp32(coefficient)))
        for row in range(hidden):
            old = values[row * 901:(row + 1) * 901]
            new = old[:899]
            new[898] = old[898] + old[899] * log_beta + old[900] * beta
            converted.extend(new)
        converted.extend(values[901 * hidden:])
    else:
        raise ValueError("Checkpoint size does not match either supported encoding")
    data = converted.tobytes()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and output.read_bytes() != data:
        raise ValueError("Refusing to replace a different converted checkpoint")
    if not output.exists():
        # Publish without replacing an existing archive entry. Concurrent
        # conversions may have identical output, but must not share a temp file.
        fd, name = tempfile.mkstemp(prefix=output.name + ".tmp.", dir=output.parent)
        temporary = Path(name)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            temporary.chmod(0o444)
            try:
                os.link(temporary, output)
            except FileExistsError:
                if output.read_bytes() != data:
                    raise ValueError("Refusing to replace a different converted checkpoint")
        finally:
            temporary.unlink(missing_ok=True)
    return {"source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "weights_sha256": hashlib.sha256(data).hexdigest(), "observation_size": 899,
            "legacy_coefficient": coefficient}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--hidden", type=int, required=True)
    parser.add_argument("--layers", type=int, required=True)
    parser.add_argument("--coefficient", type=float, default=0.001)
    args = parser.parse_args()
    print(convert(args.source, args.output, args.hidden, args.layers, args.coefficient))
