"""Download and verify the pinned official BERT safetensors checkpoint."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import requests


ROOT = Path("data/cache/bert-base-uncased")
REVISION = "bcde001674fa61ee216714dd9cca5a5f9cfa4b12"
SHA256 = "097417381d6c7230bd9e3557456d726de6e83245ec8b24f529f60198a67b203a"
WEIGHT_URL = "https://s3.amazonaws.com/models.huggingface.co/bert/bert-base-uncased-pytorch_model.bin"
CONFIG_URL = f"https://hf-mirror.com/google-bert/bert-base-uncased/resolve/{REVISION}/config.json"
WEIGHT_SIZE = 440473133


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    weight = ROOT / "pytorch_model.bin"
    if not weight.exists():
        partial = ROOT / "pytorch_model.bin.part"
        existing = partial.stat().st_size if partial.exists() else 0
        if existing > WEIGHT_SIZE:
            raise ValueError("Partial checkpoint is larger than expected")
        with partial.open("ab") as stream:
            while existing < WEIGHT_SIZE:
                end = min(existing + 8 * 1024 * 1024, WEIGHT_SIZE) - 1
                response = requests.get(WEIGHT_URL, headers={"Range": f"bytes={existing}-{end}"}, timeout=(20, 60))
                response.raise_for_status()
                if response.status_code != 206 or len(response.content) != end - existing + 1:
                    raise ValueError("Official checkpoint server did not honor the requested byte range")
                stream.write(response.content)
                existing = stream.tell()
                if existing // (50 * 1024 * 1024) != (existing - len(response.content)) // (50 * 1024 * 1024):
                    print(f"Downloaded {existing / 1e6:.0f} MB", flush=True)
        digest = hashlib.sha256()
        with partial.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != SHA256:
            raise ValueError(f"BERT checkpoint SHA-256 mismatch: {digest.hexdigest()}")
        partial.replace(weight)
    digest = hashlib.sha256()
    with weight.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != SHA256:
        raise ValueError(f"Existing BERT checkpoint SHA-256 mismatch: {digest.hexdigest()}")
    config = ROOT / "config.json"
    if not config.exists():
        response = requests.get(CONFIG_URL, timeout=30)
        response.raise_for_status()
        content = response.json()
        if content.get("hidden_size") != 768 or content.get("num_hidden_layers") != 12:
            raise ValueError("Unexpected BERT architecture")
        config.write_text(json.dumps(content, indent=2), encoding="utf-8")
    print(f"Verified {weight} ({weight.stat().st_size / 1e6:.0f} MB)", flush=True)


if __name__ == "__main__":
    main()
