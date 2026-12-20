"""Portfolio data preparation, verification and source hashing for the PEAR time-series portfolio."""

from __future__ import annotations
import csv
import datetime as dt
import hashlib
import io
import json
import math
import re
import time
from pathlib import Path
from benchmarks.pear import reproduce
from benchmarks.pear.protocol import BENCHMARK_SEEDS


ROOT = Path(__file__).resolve().parents[2]


HERE = Path(__file__).resolve().parent


THREAD_ENV = {key: "1" for key in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS",
)}


PROVENANCE = "User-supplied CSV; known unverified reconstruction; unknown provenance; NOT paper data."


def read_json(path):
    def reject(value):
        raise ValueError(f"Nonfinite JSON in {path}: {value}")
    return json.loads(Path(path).read_text(), parse_constant=reject)


def split_counts(rows):
    train, val = int(rows * .7), int(rows * .1)
    test = rows - train - val
    result = {
        "rows": {"train": train, "val": val, "test": test},
        "rolling_windows": {k: n - 63 - 21 + 1 for k, n in (("train", train), ("val", val), ("test", test))},
        "sequential_rebalances": (test - 63) // 21,
        "training_double_offset_rebalances": (test - 126) // 21,
    }
    if min(result["rolling_windows"].values()) <= 0 or min(result["sequential_rebalances"], result["training_double_offset_rebalances"]) <= 0:
        raise ValueError("Insufficient rows for nonempty native train/val/test and BOTH regret evaluators")
    return result


def inspect_csv(raw):
    """Validate parsed fields, but never reserialize numeric data or row bytes."""
    lines = raw.splitlines(keepends=True)
    if not lines:
        raise ValueError("Empty CSV")
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    header = next(reader)
    if len(header) != 90 or header[0].lower() != "date" or len(set(header)) != 90:
        raise ValueError("Expected Date first and 89 uniquely named asset columns")
    if any(not name or name.lower() == "date" for name in header[1:]):
        raise ValueError("Invalid asset header")
    # A parsed, single-line header plus a narrowly matched first token permits
    # quoted Date/BOM/CRLF without touching any numeric field text or row bytes.
    token = re.match(rb'^(?:\xef\xbb\xbf)?(?P<quote>"?)(?P<date>date)(?P=quote),', lines[0], re.I)
    if token is None or reader.line_num != 1:
        raise ValueError("Unsupported Date header; no lossy CSV rewriting allowed")
    start, end = token.span("date")
    normalized = raw[:start] + b"Date" + raw[end:]
    first = previous = None
    rows = 0
    for row in reader:
        rows += 1
        if len(row) != 90:
            raise ValueError(f"Row {rows}: expected date and 89 numeric fields")
        date = dt.date.fromisoformat(row[0])
        if date.isoformat() != row[0] or (previous is not None and date <= previous):
            raise ValueError(f"Row {rows}: dates must be unique, strictly ascending ISO dates")
        first, previous = first or date, date
        for field in row[1:]:
            value = float(field)
            if not math.isfinite(value) or abs(value) > 3.4028234663852886e38:
                raise ValueError(f"Row {rows}: nonfinite numeric field (including float32 overflow)")
    counts = split_counts(rows)
    return normalized, {
        "rows": rows, "n_assets": 89, "asset_columns": header[1:],
        "first_date": first.isoformat(), "last_date": previous.isoformat(),
        "splits": counts, "normalization": "Date header token ONLY; all other bytes unchanged",
    }


def prepare_data(source, destination):
    """Submit-time helper. Create a NEW directory; return its manifest dict.

    Retain this directory, and pass it (or its manifest/normalized path) to stage.
    The original source is never modified. All hashes refer to actual bytes.
    """
    source, destination = Path(source).resolve(), Path(destination).resolve()
    raw = source.read_bytes()
    normalized, details = inspect_csv(raw)
    digest = hashlib.sha256(raw).hexdigest()
    if reproduce.sha256(source) != digest:
        raise ValueError("Source CSV changed during preparation")
    destination.mkdir(parents=True, exist_ok=False)
    for name, content in (("original.csv", raw), ("normalized.csv", normalized)):
        with (destination / name).open("xb") as handle:
            handle.write(content)
    record = {
        "schema": 1, "provenance": PROVENANCE, "paper_data_verified": False,
        "prepared_unix": time.time(), "user_original_path": str(source),
        "user_original_sha256": digest, "original_sha256": digest,
        "normalized_sha256": hashlib.sha256(normalized).hexdigest(),
        "original_path": str(destination / "original.csv"),
        "normalized_path": str(destination / "normalized.csv"), **details,
    }
    reproduce.write_json(destination / "manifest.json", record)
    return record


def verify_data(directory):
    directory = Path(directory).resolve()
    record = read_json(directory / "manifest.json")
    original, normalized = directory / "original.csv", directory / "normalized.csv"
    expected, details = inspect_csv(original.read_bytes())
    if (record["user_original_sha256"] != reproduce.sha256(original)
            or record["original_sha256"] != reproduce.sha256(original)
            or record["normalized_sha256"] != reproduce.sha256(normalized)
            or normalized.read_bytes() != expected
            or any(record.get(key) != value for key, value in details.items())
            or record.get("paper_data_verified") is not False
            or record.get("provenance") != PROVENANCE):
        raise ValueError("Prepared dataset/manifest changed or has invalid provenance")
    return record


def source_hashes():
    paths = set(HERE.glob("*.py")) | {HERE / "paper_targets.json", HERE / "provenance.json"}
    paths.update(p for p in reproduce.UPSTREAM.rglob("*")
                 if p.is_file() and p.suffix in (".py", ".sh", ".yml", ".yaml") and "__pycache__" not in p.parts)
    return {str(p.relative_to(ROOT)): reproduce.sha256(p) for p in sorted(paths)}
