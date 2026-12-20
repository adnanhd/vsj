"""Paths and file helpers for the pinned PEAR release in upstream/."""

from __future__ import annotations
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent


UPSTREAM = HERE / "upstream"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    with Path(path).open("x") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")
