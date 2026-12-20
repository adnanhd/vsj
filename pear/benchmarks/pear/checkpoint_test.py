"""Evaluate a frozen validation-selected checkpoint without training it again.

Original artifacts are read-only. Cache/checkpoint/configuration identities are
verified, and inherited training metrics are explicitly distinguished from the
new test-only work. A previously scored checkpoint is never scored twice.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from benchmarks.pear.clean_config import Arm, cache_name, validate_degree
from benchmarks.pear.clean_worker import atomic_json
from benchmarks.pear.reproduce import UPSTREAM, sha256, write_json


def configuration_key(arm):
    """Ignore only bookkeeping; all numerical/training axes must agree."""
    return {key: value for key, value in arm.record().items()
            if key not in ("name", "seeds", "evaluate_test")}


def checked_source(source, arm, seed, data_dir, degree=8):
    degree = validate_degree(degree)
    source = Path(source).resolve()
    config = json.loads((source / "configuration.json").read_text())
    result = json.loads((source / "result.json").read_text())
    if any(validate_degree(record.get("degree", 8)) != degree for record in (config, result)):
        raise ValueError("Reused checkpoint degree does not match the requested degree")
    exit_path = source / "exit.json"
    if exit_path.exists():
        if json.loads(exit_path.read_text()).get("returncode") != 0:
            raise ValueError("Reused checkpoint source exit was not successful")
    elif degree != 8:
        raise ValueError("Reused checkpoint requires a successful source exit record")
    if configuration_key(Arm(**config["arm"])) != configuration_key(arm):
        raise ValueError("Reused checkpoint configuration does not match the frozen arm")
    if result["seed"] != seed or config["seed"] != seed or result["status"] != "completed":
        raise ValueError("Only a completed matching seed can be reused")
    if config["epochs"] != 10000:
        raise ValueError("Do not reuse smoke runs or changed training budgets")
    checkpoint = Path(result["checkpoint"])
    if sha256(checkpoint) != result["checkpoint_sha256"]:
        raise ValueError("Saved checkpoint changed after its original evaluation")
    if sha256(Path(data_dir) / cache_name(seed, degree)) != result["data_sha256"]:
        raise ValueError("Test cache differs from the checkpoint's original split")
    if not math.isfinite(result["best_validation_regret"]):
        raise ValueError("Checkpoint has no finite validation selection")
    if result["test_evaluated"] and not math.isfinite(result["test_regret"]):
        raise ValueError("Recorded test result is nonfinite")
    return result


def reuse_record(source, result, arm):
    return {
        **result, "arm": arm.name, "reused_training": True,
        "new_training_seconds": 0.0, "source_trial": str(Path(source).resolve()),
        "source_result_sha256": sha256(Path(source) / "result.json"),
        "source_configuration_sha256": sha256(Path(source) / "configuration.json"),
        "training_metrics_note": "Training/checkpoint selection metrics inherited, not new work or same-host timing",
    }


def run(args):
    degree = validate_degree(getattr(args, "degree", 8))
    arm = Arm(**json.loads(args.arm_config.read_text()))
    if not arm.evaluate_test:
        raise ValueError("Test-only worker requires an explicitly test-enabled frozen arm")
    source, trial, data_dir = args.source_trial.resolve(), args.trial.resolve(), args.data_dir.resolve()
    original = checked_source(source, arm, args.seed, data_dir, degree=degree)
    if original["test_evaluated"]:
        raise ValueError("Already scored checkpoint must reuse its result, not reevaluate")
    cpus = [int(value) for value in args.cpus.split(",")]
    if not cpus or not set(cpus) <= os.sched_getaffinity(0):
        raise ValueError("Invalid CPU affinity")
    os.sched_setaffinity(0, cpus)
    trial.mkdir(parents=True, exist_ok=False)
    state = reuse_record(source, original, arm)
    state.update(status="test_only", gpu=args.gpu, pid=os.getpid(), degree=degree,
                 cpu_affinity=cpus, evaluation_mode="saved_checkpoint_test_only")
    atomic_json(trial / "progress.json", state)
    write_json(trial / "configuration.json", {
        "arm": arm.record(), "seed": args.seed, "degree": degree, "source_trial": str(source),
        "data_dir": str(data_dir), "epochs": 10000,
        "max_seconds": json.loads((source / "configuration.json").read_text())["max_seconds"],
        "evaluation_mode": "saved_checkpoint_test_only", "validation_workers": args.validation_workers,
    })
    started = time.perf_counter()
    scorer = None
    try:
        sys.path[:0] = [str(UPSTREAM / "pkg"), str(UPSTREAM)]
        import numpy as np
        import torch
        from experiments.lp.run import OptDatasetCached
        from projection.models import build_network
        from benchmarks.pear.parallel_score import BinaryScorer

        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Test worker requires exactly its allocated CUDA device")
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.cuda.set_device(0)
        with np.load(data_dir / cache_name(args.seed, degree), allow_pickle=False) as data:
            dataset = OptDatasetCached(data["x"][-500:], data["c"][-500:],
                                       data["test_sols"], data["test_objs"])
            scorer = BinaryScorer(data["weights"], data["caps"], args.validation_workers)
        if len(dataset) != 500:
            raise ValueError("Native 500-instance test split required")
        model = build_network(5, 100, None)
        model.load_state_dict(torch.load(original["checkpoint"], map_location="cpu", weights_only=True))
        model.to("cuda")
        loader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=False)
        t0 = time.perf_counter()
        value = float(scorer.regret(model, loader))
        if not math.isfinite(value):
            raise RuntimeError("Nonfinite test regret")
        state.update(
            status="completed", test_regret=value, test_evaluated=True,
            test_evaluation_seconds=time.perf_counter() - t0,
            test_cuda_device_name=torch.cuda.get_device_name(0),
            new_work_wall_seconds=time.perf_counter() - started,
            test_oracle_status="500 Gurobi OPTIMAL checks enforced by BinaryScorer",
            test_execution_deviation="Independent test-only warm starts, same model/tolerances/ordered ratio-of-sums",
            updated_unix=time.time(),
        )
        # Never pass inherited native test/MSE values off as the new evaluation.
        state["native_result"] = None
        atomic_json(trial / "progress.json", state)
        write_json(trial / "result.json", state)
        print(f"TEST ONLY {arm.name} seed={args.seed} regret={100 * value:.6f}%", flush=True)
    except BaseException as error:
        state.update(status="failed", error=f"{type(error).__name__}: {error}")
        atomic_json(trial / "progress.json", state)
        write_json(trial / "failure.json", state)
        raise
    finally:
        if scorer is not None:
            scorer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-trial", type=Path, required=True)
    parser.add_argument("--arm-config", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--degree", type=int, choices=(4, 6, 8), default=8)
    parser.add_argument("--trial", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--cpus", required=True)
    parser.add_argument("--validation-workers", type=int, default=2)
    args = parser.parse_args()
    if args.seed < 0 or args.validation_workers < 1:
        parser.error("Nonnegative seed and positive worker count required")
    run(args)


if __name__ == "__main__":
    main()