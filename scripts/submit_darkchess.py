#!/usr/bin/env python3
"""Package a native PufferLib Darkchess checkpoint; optionally upload to MIT."""

from __future__ import annotations

import argparse
import configparser
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
import uuid
import zipfile

ROOT = Path(__file__).resolve().parents[1]
API = "https://6s890.lids.mit.edu"
MAX_ARCHIVE = 128 * 1024**2
MAX_EXPANDED = 512 * 1024**2
SOURCE_FILES = (
    "LICENSE", "src/puffercpu.c", "ocean/darkchess/rules.h",
    "ocean/darkchess/arena_state.h", "ocean/darkchess/arena.c",
)


def policy_config(config_path: Path) -> tuple[int, int]:
    config = configparser.ConfigParser(interpolation=None)
    with config_path.open() as stream:
        config.read_file(stream)
    if config.get("base", "env_name") != "darkchess":
        raise ValueError("Expected the saved Darkchess run configuration")
    raw_hidden = float(config.get("policy", "hidden_size"))
    raw_layers = float(config.get("policy", "num_layers"))
    if not math.isfinite(raw_hidden) or not math.isfinite(raw_layers) or not raw_hidden.is_integer() or not raw_layers.is_integer():
        raise ValueError("Hidden size and layer count must be finite integers")
    hidden, layers = int(raw_hidden), int(raw_layers)
    if not 8 <= hidden <= 2048 or hidden % 8 or not 1 <= layers <= 16:
        raise ValueError("Unsupported hidden size/layer count")
    return hidden, layers


def package(checkpoint: Path, config: Path, output: Path, *, coefficient=0.001, temperature=1.0, seed=73) -> dict:
    if not math.isfinite(coefficient) or coefficient <= 0 or not math.isfinite(temperature) or temperature < 0:
        raise ValueError("Entropy coefficient must be positive and sampling temperature nonnegative")
    if not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("Seed must be an integer in [0, 2**32)")
    hidden, layers = policy_config(config)
    cfg = configparser.ConfigParser(interpolation=None)
    cfg.read(config)
    observation_size = cfg.getint("base", "observation_size", fallback=901)
    if observation_size not in (899, 901):
        raise ValueError("Unsupported observation encoding")
    version = 2 if observation_size == 899 else 1
    binary = ROOT / "build/darkchess_bot_static"
    if not binary.is_file():
        raise ValueError("Build the CPU bot first: bash scripts/build_darkchess.sh cpu")
    arguments = [str(hidden), str(layers), str(coefficient), str(temperature), str(seed), str(version)]
    subprocess.run(
        [str(binary), str(checkpoint.resolve()), *arguments, "--check"],
        check=True, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    manifest = {
        "format_version": version,
        "game": "mit_fow_darkchess",
        "observation_encoding": "fog_onehot_14_ply_turn_constant_v2" if version == 2 else "fog_onehot_14_ply_turn_constant_logcoef_coef_v1",
        "observation_size": observation_size,
        "action_encoding": "mover_relative_64x73_plus_noop",
        "action_count": 4673,
        "architecture": "pufferlib_mingru",
        "hidden_size": hidden,
        "num_layers": layers,
        "entropy_coefficient": coefficient if version == 1 else None,
        "training_entropy_schedule": cfg.get("train", "entropy_schedule", fallback="per_episode"),
        "sampling_temperature": temperature,
        "seed": seed,
        "weights_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
        "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
    }
    launcher = "#!/bin/sh\nset -eu\ncd -- \"$(dirname -- \"$0\")\"\nexec ./bot weights.bin "
    launcher += " ".join(shlex.quote(value) for value in arguments) + "\n"
    # Explicit allowlist: credentials, logs, optimizer state, other runs, and
    # unrelated files are never enumerated into the archive.
    files = {"bot": binary, "weights.bin": checkpoint}
    files.update({"source/" + name: ROOT / name for name in SOURCE_FILES})
    text_files = {"run.sh": launcher, "manifest.json": json.dumps(manifest, indent=2) + "\n"}
    expanded = sum(path.stat().st_size for path in files.values()) + sum(len(s.encode()) for s in text_files.values())
    if expanded > MAX_EXPANDED:
        raise ValueError("Submission exceeds 512 MiB expanded")
    output = output.resolve()
    if output in {path.resolve() for path in files.values()} or output == config.resolve():
        raise ValueError("Archive output must not overwrite an input")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".zip", delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        with zipfile.ZipFile(temporary_path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for name, path in files.items():
                info = zipfile.ZipInfo(name)
                info.external_attr = (0o100755 if name == "bot" else 0o100644) << 16
                info.compress_type = zipfile.ZIP_DEFLATED
                archive.writestr(info, path.read_bytes())
            for name, content in text_files.items():
                info = zipfile.ZipInfo(name)
                info.external_attr = (0o100755 if name == "run.sh" else 0o100644) << 16
                info.compress_type = zipfile.ZIP_DEFLATED
                archive.writestr(info, content)
        if temporary_path.stat().st_size > MAX_ARCHIVE:
            raise ValueError("Submission exceeds 128 MiB compressed")
        temporary_path.replace(output)
    finally:
        temporary_path.unlink(missing_ok=True)
    return manifest


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def read_token(token_file: Path) -> str:
    token = (os.environ.get("FOW_TOKEN") or token_file.read_text()).strip()
    if not re.fullmatch(r"[0-9a-fA-F]{64}", token):
        raise ValueError("Expected a 64-character team token in FOW_TOKEN or --token-file")
    return token


def request(path: str, token: str, *, body=None, content_type=None) -> dict:
    headers = {"Authorization": "Bearer " + token, "Accept": "application/json"}
    if content_type:
        headers["Content-Type"] = content_type
    req = urllib.request.Request(API + path, data=body, headers=headers)
    try:
        with urllib.request.build_opener(NoRedirect).open(req, timeout=60) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        detail = error.read(4096).decode(errors="replace").replace(token, "[redacted]")
        raise RuntimeError(f"Arena HTTP {error.code}: {detail}") from None
    except urllib.error.URLError as error:
        raise RuntimeError(f"Arena connection failed: {str(error.reason).replace(token, '[redacted]')}") from None


def upload(archive: Path, token: str, *, activate=False) -> dict:
    boundary = "puffer-" + uuid.uuid4().hex
    # Fixed filename prevents multipart header injection from local paths.
    body = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="darkchess.zip"\r\n'
        "Content-Type: application/zip\r\n\r\n"
    ).encode() + archive.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    return request(
        f"/api/submissions?autoActivate={str(activate).lower()}", token,
        body=body, content_type="multipart/form-data; boundary=" + boundary,
    )["submission"]


def wait_submission(submission_id, token, *, timeout=900):
    deadline = time.monotonic() + timeout
    previous = None
    while time.monotonic() < deadline:
        submissions = request("/api/submissions", token)["submissions"]
        submission = next((item for item in submissions if item["id"] == submission_id), None)
        if submission is None:
            raise RuntimeError("Uploaded submission is missing from the arena response")
        status = submission["status"]
        if status != previous:
            print("Arena status:", status, flush=True)
            previous = status
        if status in {"active", "validated"}:
            return submission
        if status in {"rejected", "cancelled", "failed"}:
            raise RuntimeError(f"Arena validation {status}; inspect the private submission logs")
        time.sleep(5)
    raise TimeoutError("Validation is pending; use the Submit page to inspect this version")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--config", type=Path, required=True, help="Saved logs/.../RUN.ini for these weights")
    parser.add_argument("--output", type=Path, default=ROOT / "submissions/darkchess.zip")
    parser.add_argument("--entropy-coef", type=float, default=0.001)
    parser.add_argument("--sampling-temperature", type=float, default=1)
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--upload", action="store_true", help="Upload the built archive to MIT")
    parser.add_argument("--activate", action="store_true", help="Activate automatically after successful validation")
    parser.add_argument("--no-wait", action="store_true")
    parser.add_argument("--token-file", type=Path, default=ROOT / ".fow-token")
    args = parser.parse_args(argv)
    if args.activate and not args.upload:
        parser.error("--activate requires --upload")
    try:
        manifest = package(args.checkpoint, args.config, args.output, coefficient=args.entropy_coef,
                           temperature=args.sampling_temperature, seed=args.seed)
        print(f"Packaged {args.output}: hidden={manifest['hidden_size']}, layers={manifest['num_layers']}")
        if args.upload:
            token = read_token(args.token_file)
            result = upload(args.output, token, activate=args.activate)
            receipt = {"id": result["id"], "version": result["version"], "archive": str(args.output),
                       "weights_sha256": manifest["weights_sha256"], "auto_activate": args.activate}
            args.output.with_suffix(".receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
            print(f"Uploaded version {result['version']} ({result['id']})", flush=True)
            if not args.no_wait:
                wait_submission(result["id"], token)
    except (OSError, ValueError, KeyError, configparser.Error, RuntimeError, subprocess.CalledProcessError) as error:
        if isinstance(error, subprocess.CalledProcessError):
            parser.exit(1, "submit: checkpoint validation failed: " + (error.stderr or "unknown error"))
        parser.exit(1, f"submit: {error}\n")


if __name__ == "__main__":
    main()
