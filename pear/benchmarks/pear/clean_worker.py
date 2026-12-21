"""One clean trial, retaining the released data/model/optimizer/training loop.

Changes are explicit: a selected backward, Gurobi Threads=1, CPU affinity,
observational instrumentation, and withholding candidate test evaluation.
Data-cache locking ends BEFORE training, never serializing the GPU queues.
An arm with backward "mse" trains PEAR's own MSE trainer (its --method mse).
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import resource
import sys
import threading
import time
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from benchmarks.pear.clean_config import (
    ARM_BY_NAME, BATCH_SIZE, MAX_EPOCHS, MAX_SECONDS, TRAIN_SIZE, cache_name,
    validate_degree,
)
from benchmarks.pear.reproduce import UPSTREAM, sha256, write_json


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def append_json(path, value):
    with path.open("a") as stream:
        stream.write(json.dumps(value, allow_nan=False) + "\n")


def model_hash(model):
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


class TestWithheld(Exception):
    """End a candidate run after restored-checkpoint training, before testing."""


def run(args):
    degree = validate_degree(getattr(args, "degree", 8))
    arm = ARM_BY_NAME[args.arm]
    if args.arm_config is not None:
        from benchmarks.pear.clean_config import Arm

        arm = Arm(**json.loads(args.arm_config.read_text()))
    if args.validation_only:
        arm = replace(arm, evaluate_test=False)
    trial, shared = args.trial.resolve(), args.data_dir.resolve()
    trial.mkdir(parents=True, exist_ok=False)
    shared.mkdir(parents=True, exist_ok=True)
    cpus = [int(cpu) for cpu in args.cpus.split(",")]
    if not cpus or not set(cpus) <= os.sched_getaffinity(0):
        raise ValueError("Invalid CPU affinity allocation")
    os.sched_setaffinity(0, cpus)
    started = time.perf_counter()
    state = {
        "arm": arm.name, "seed": args.seed, "gpu": args.gpu, "pid": os.getpid(),
        "degree": degree,
        "cpu_affinity": sorted(os.sched_getaffinity(0)), "status": "starting",
        "optimizer_steps": 0, "epochs_completed": 0, "validation": [],
        "phase_seconds": {"forward": 0.0, "backward": 0.0, "optimizer": 0.0,
                          "validation": 0.0, "test": 0.0},
        "training_seconds": 0.0, "test_evaluated": False,
    }
    solver_statuses, solver_seconds = defaultdict(Counter), Counter()
    phase = "setup"
    training_started = None

    def publish(event=None):
        usage = resource.getrusage(resource.RUSAGE_SELF)
        state.update(
            wall_seconds=time.perf_counter() - started,
            cpu_user_seconds=usage.ru_utime, cpu_system_seconds=usage.ru_stime,
            peak_rss_mib=usage.ru_maxrss / 1024,
            solver_status_counts={key: dict(value) for key, value in solver_statuses.items()},
            solver_seconds=dict(solver_seconds), updated_unix=time.time(),
        )
        if training_started is not None and state["status"] in ("training", "validation"):
            state["training_seconds"] = time.perf_counter() - training_started
        atomic_json(trial / "progress.json", state)
        if event:
            append_json(trial / "events.jsonl", {"event": event, **state})

    publish("starting")
    write_json(trial / "configuration.json", {
        **{key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "trial": str(trial), "data_dir": str(shared), "arm": arm.record(), "degree": degree,
    })
    sys.path[:0] = [str(UPSTREAM / "pkg"), str(UPSTREAM)]
    import gurobipy as gp
    import numpy as np
    import osqp
    import torch
    import pyepo
    import experiments.lp.run as native_run
    from benchmarks.pear.vsj import VSJLoss
    from benchmarks.pear.parallel_score import BinaryScorer

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Worker requires exactly its assigned visible CUDA device")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.cuda.set_device(0)
    state["cuda_device_name"] = torch.cuda.get_device_name(0)
    state["pyepo_source"] = str(Path(pyepo.__file__).resolve())
    if not Path(pyepo.__file__).resolve().is_relative_to(UPSTREAM):
        raise RuntimeError("The modified pinned PyEPO, not public PyEPO, is required")

    original_osqp = osqp.OSQP.solve
    original_optimize = gp.Model.optimize
    audit_lock = threading.Lock()

    def osqp_solve(self, *pos, **kw):
        t0 = time.perf_counter()
        result = original_osqp(self, *pos, **kw)
        solver_seconds[f"{phase}/osqp"] += time.perf_counter() - t0
        solver_statuses[f"{phase}/osqp"][str(result.info.status)] += 1
        if (
            result.info.status_val not in (1, 2, 7)
            or result.x is None or result.y is None
            or not np.isfinite(result.x).all() or not np.isfinite(result.y).all()
        ):
            raise RuntimeError(f"Invalid OSQP iterate: {result.info.status}")
        return result

    def optimize(self, *pos, **kw):
        if self.Params.Threads != 1:
            self.Params.Threads = 1
        t0 = time.perf_counter()
        result = original_optimize(self, *pos, **kw)
        with audit_lock:
            solver_seconds[f"{phase}/gurobi"] += time.perf_counter() - t0
            solver_statuses[f"{phase}/gurobi"][str(self.Status)] += 1
        if self.Status != gp.GRB.OPTIMAL:
            raise RuntimeError(f"Nonoptimal binary scoring/oracle status: {self.Status}")
        return result

    osqp.OSQP.solve = osqp_solve
    gp.Model.optimize = optimize
    native_args = SimpleNamespace(
        prob="ks", method="mse" if arm.backward == "mse" else "projection", num_item=100, feat_dim=5,
        deg=degree, noise=0.0, n_train=1000, n_val=500, n_test=500, epochs=args.epochs, batch=BATCH_SIZE,
        lr=arm.learning_rate, epsilon=0.01, fwd_smooth=0.1, ni_eta=0.1,
        ni_reg=1e-8, ni_delta=1e-6, seed=args.seed, hidden=[], smoothing=20,
        n_samples=1, sigma=1.0, threshold=-0.1, no_data_cache=False,
        save_dir=str(trial / "results"), data_cache_dir=str(shared), grid=[5, 5],
    )
    original_create = native_run.create_trainer
    original_regret = pyepo.metric.regret
    trainer_box, loaders = [], {}
    scorer = None
    last_forward_end = None
    epoch_order = hashlib.sha256()
    total_order = hashlib.sha256()
    steps_per_epoch = math.ceil(TRAIN_SIZE / BATCH_SIZE)
    # Retain historical degree-8 metadata names without coupling other degrees.
    cache_key = f"seed{args.seed}" + (f"_deg{degree}" if degree != 8 else "")
    lock = (shared / f"{cache_key}.lock").open("a")
    lock_held = False

    def release_cache():
        nonlocal lock_held
        if lock_held:
            fcntl.flock(lock, fcntl.LOCK_UN)
            lock_held = False

    def regret(model, optmodel, loader):
        nonlocal phase
        is_validation = loader is loaders.get("validation")
        if not is_validation and not arm.evaluate_test:
            state["test_evaluated"] = False
            print("TEST WITHHELD: validation-only search candidate", flush=True)
            raise TestWithheld
        phase = "validation" if is_validation else "test"
        state["status"] = phase
        publish()
        t0 = time.perf_counter()
        value = scorer.regret(model, loader) if scorer is not None else original_regret(model, optmodel, loader)
        elapsed = time.perf_counter() - t0
        if not np.isfinite(value):
            raise RuntimeError(f"Nonfinite {phase} regret")
        state["phase_seconds"][phase] += elapsed
        if not is_validation:
            state["test_evaluated"] = True
            state["test_regret"] = float(value)
        phase = "train" if is_validation else "test"
        state["status"] = "training" if is_validation else "test"
        return value

    def create_trainer(*pos, **kw):
        nonlocal training_started, phase, last_forward_end, epoch_order, scorer
        trainer = original_create(*pos, **kw)
        trainer.max_time = args.max_seconds
        if arm.backward not in ("native", "mse"):
            trainer.loss_fn = VSJLoss(trainer.loss_fn, arm)
        trainer_box.append(trainer)
        if args.validation_workers > 1:
            scorer = BinaryScorer(trainer.opt_model.weights, trainer.opt_model.capacity, args.validation_workers)
        state["validation_workers"] = args.validation_workers
        state["initial_model_sha256"] = model_hash(trainer.net)
        state["initial_torch_rng_sha256"] = hashlib.sha256(
            torch.get_rng_state().numpy().tobytes()
        ).hexdigest()
        torch.save(trainer.net.state_dict(), trial / "initial_model.pt")
        path = shared / cache_name(args.seed, degree)
        state["data_sha256"] = sha256(path)
        cache_manifest = shared / f"{cache_key}_sha256.json"
        if cache_manifest.exists():
            if json.loads(cache_manifest.read_text())["sha256"] != state["data_sha256"]:
                raise RuntimeError("Shared data cache changed across paired methods")
        else:
            write_json(cache_manifest, {"path": str(path), "sha256": state["data_sha256"]})
        release_cache()
        original_compute, original_step = trainer._compute_loss, trainer.optimizer.step
        original_train, original_early = trainer.train, trainer.early_stop.step

        def compute(batch):
            nonlocal last_forward_end
            data = batch[0].numpy().tobytes()
            epoch_order.update(data)
            total_order.update(data)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            value = original_compute(batch)
            torch.cuda.synchronize()
            last_forward_end = time.perf_counter()
            state["phase_seconds"]["forward"] += last_forward_end - t0
            return value

        def optimizer_step(*step_pos, **step_kw):
            nonlocal epoch_order
            torch.cuda.synchronize()
            state["phase_seconds"]["backward"] += time.perf_counter() - last_forward_end
            gradients = torch.cat([
                parameter.grad.detach().reshape(-1)
                for parameter in trainer.net.parameters() if parameter.grad is not None
            ])
            norm = float(torch.linalg.vector_norm(gradients.double()).item())
            if not math.isfinite(norm):
                raise FloatingPointError("Nonfinite predictor gradient")
            state["last_gradient_norm"] = norm
            if isinstance(trainer.loss_fn, VSJLoss) and trainer.loss_fn.diagnostics:
                state["backward_diagnostics"] = dict(trainer.loss_fn.diagnostics)
            t0 = time.perf_counter()
            result = original_step(*step_pos, **step_kw)
            torch.cuda.synchronize()
            state["phase_seconds"]["optimizer"] += time.perf_counter() - t0
            state["optimizer_steps"] += 1
            if state["optimizer_steps"] % steps_per_epoch == 0:
                state["epochs_completed"] = state["optimizer_steps"] // steps_per_epoch
                order = {
                    "epoch_zero_based": state["epochs_completed"] - 1,
                    "sha256": epoch_order.hexdigest(),
                }
                append_json(trial / "minibatch_orders.jsonl", order)
                epoch_order = hashlib.sha256()
                state["training_order_sha256"] = total_order.hexdigest()
                state["peak_cuda_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
                publish("epoch")
            return result

        def early(value, epoch, model):
            stop = original_early(value, epoch, model)
            record = {
                "epoch_zero_based": epoch, "optimizer_steps": state["optimizer_steps"],
                "regret": float(value), "best_regret": float(trainer.early_stop.best_val),
                "training_seconds": time.perf_counter() - training_started,
                "stop": bool(stop),
            }
            state["validation"].append(record)
            state["best_validation_regret"] = float(trainer.early_stop.best_val)
            state["best_epoch_zero_based"] = trainer.early_stop.best_epoch
            if stop:
                state["stopping_reason"] = "native_early_stopping"
            publish("validation")
            print(
                f"VALIDATION {arm.name} seed={args.seed} epoch={epoch} "
                f"regret={100 * value:.6f}% steps={state['optimizer_steps']} "
                f"seconds={record['training_seconds']:.2f}", flush=True,
            )
            return stop

        def train(trainloader, valloader=None):
            nonlocal training_started, phase
            loaders["validation"] = valloader
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            state["status"], phase = "training", "train"
            training_started = time.perf_counter()
            publish("training_started")
            result = original_train(trainloader, valloader)
            torch.cuda.synchronize()
            state["training_seconds"] = time.perf_counter() - training_started
            state["status"] = "trained"
            state.setdefault(
                "stopping_reason",
                "native_time_cap" if state["training_seconds"] > trainer.max_time
                else "epoch_ceiling",
            )
            state["checkpoint"] = trainer.save_path
            state["checkpoint_sha256"] = sha256(trainer.save_path)
            publish("training_finished")
            return result

        trainer._compute_loss, trainer.optimizer.step = compute, optimizer_step
        trainer.early_stop.step, trainer.train = early, train
        return trainer

    native_run.create_trainer, pyepo.metric.regret = create_trainer, regret
    try:
        state["status"] = "waiting_data_cache"
        publish()
        fcntl.flock(lock, fcntl.LOCK_EX)
        lock_held = True
        state["status"] = "preparing_data"
        publish()
        try:
            native_result = native_run.train(native_args)
            state["native_result"] = native_result
        except TestWithheld:
            if arm.evaluate_test or not trainer_box or state["status"] != "trained":
                raise
            state["native_result"] = None
        state["status"] = "completed"
        state["steps_per_training_second"] = state["optimizer_steps"] / state["training_seconds"]
        state["compute_seconds"] = sum(state["phase_seconds"][key] for key in ("forward", "backward", "optimizer"))
        state["steps_per_compute_second"] = state["optimizer_steps"] / state["compute_seconds"]
        state["test_regret"] = state.get("test_regret")
        publish("completed")
        write_json(trial / "result.json", state)
        print(f"COMPLETED {arm.name} seed={args.seed}", flush=True)
    except BaseException as error:
        state.update(status="failed", error=f"{type(error).__name__}: {error}")
        publish("failed")
        write_json(trial / "failure.json", state)
        raise
    finally:
        release_cache()
        lock.close()
        if scorer is not None:
            scorer.close()
        osqp.OSQP.solve, gp.Model.optimize = original_osqp, original_optimize
        native_run.create_trainer, pyepo.metric.regret = original_create, original_regret


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARM_BY_NAME, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--degree", type=int, choices=(4, 6, 8), default=8)
    parser.add_argument("--trial", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--cpus", required=True)
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--max-seconds", type=float, default=MAX_SECONDS)
    parser.add_argument("--validation-workers", type=int, default=1)
    parser.add_argument("--arm-config", type=Path)
    parser.add_argument("--validation-only", action="store_true")
    args = parser.parse_args()
    if args.seed < 0 or args.epochs <= 0 or args.validation_workers <= 0 or not math.isfinite(args.max_seconds) or args.max_seconds <= 0:
        parser.error("Seed must be nonnegative and budgets positive and finite")
    run(args)


if __name__ == "__main__":
    main()