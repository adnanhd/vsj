"""One run of Fig. 4(a, b): constraint weights and dXPP on the binary knapsack (run_ablation.sh).

PEAR's data, initialization, OSQP forward and trainer; prior 10 I, metric 0.1 I; mu on the bounds and 10 mu on the
capacity row; learning rate 0.003, batch 32, validation every 10 epochs, PEAR's early stopping. The arms differ only in
the weights of the constraint rows, except dxpp, which replaces the whole layer by dXPP's. The model with the best
validation regret is scored on the test split once, unless --validation-only. Writes result.json and result.csv into --out.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / "benchmarks" / "pear" / "upstream"
sys.path.insert(0, str(ROOT))

from benchmarks.pear.clean_config import (  # noqa: E402
    BATCH_SIZE, CURVATURE, DELTA, EPSILON, INJECTION, MAX_EPOCHS, MAX_SECONDS, RIDGE,
    TEST_SIZE, TRAIN_SIZE, VAL_SIZE, Arm,
)

PERMUTATION_BASE = 20260922


@dataclass(frozen=True)
class WeightArm(Arm):
    weight_mode: str = "adaptive"
    permutation_seed: int | None = None
    dxpp_zeta: float = 10.0
    dxpp_delta: float = 0.01


BASE = WeightArm("adaptive", "adaptive", learning_rate=0.003, mu=0.01,
                 capacity_mu_scale=10.0, seeds=tuple(range(5)))
ARMS = {
    "adaptive": BASE,
    "shuffled": replace(BASE, name="shuffled", weight_mode="shuffled"),
    "zero": replace(BASE, name="zero", weight_mode="zero"),
    "dxpp": replace(BASE, name="dxpp", learning_rate=0.01),
    "adaptive_mu10": replace(BASE, name="adaptive_mu10", mu=10.0),
    "adaptive_mu1": replace(BASE, name="adaptive_mu1", mu=1.0),
    "adaptive_mu0.1": replace(BASE, name="adaptive_mu0.1", mu=0.1),
    "adaptive_mu0.001": replace(BASE, name="adaptive_mu0.001", mu=0.001),
    # Adaptive VSJ-PEAR of Table 5, for the constraint agreement of Table 22 (relax_agreement.py)
    "vjp_cap": WeightArm("vjp_cap", "vjp", learning_rate=0.003, mu=1.0, metric_style="capacity", seeds=tuple(range(5))),
}


class TestReached(Exception):
    """Raised at PEAR's test-scoring call, after the best model is restored."""


def model_hash(model):
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def build_arm(args):
    arm = ARMS[args.arm]
    changes = {}
    if args.lr is not None:
        changes["learning_rate"] = args.lr
    if args.capacity_mu_scale is not None:
        changes["capacity_mu_scale"] = args.capacity_mu_scale
    if args.dxpp_zeta is not None:
        changes["dxpp_zeta"] = args.dxpp_zeta
    if args.dxpp_delta is not None:
        changes["dxpp_delta"] = args.dxpp_delta
    if arm.weight_mode == "shuffled":
        changes["permutation_seed"] = args.permutation_base + 1000 * args.seed
    return replace(arm, **changes)


def run(args):
    arm = build_arm(args)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    data_dir = (args.data_dir or out / "data").resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    sys.path[:0] = [str(UPSTREAM / "pkg"), str(UPSTREAM)]
    import gurobipy as gp
    import numpy as np
    import torch
    import pyepo
    import experiments.lp.run as native_run
    from benchmarks.pear.dxpp_layer import DXPPLoss
    from benchmarks.pear.vsj import VSJLoss

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    torch.set_num_threads(1)
    original_optimize = gp.Model.optimize

    def optimize(self, *pos, **kw):
        self.Params.Threads = 1
        return original_optimize(self, *pos, **kw)

    state = {"arm": asdict(arm), "seed": args.seed, "device": args.device,
             "time_cap_seconds": args.time_cap, "epoch_cap": args.epochs,
             "degree": args.degree, "validation": [], "optimizer_steps": 0}
    steps_per_epoch = math.ceil(TRAIN_SIZE / BATCH_SIZE)
    holder = {}
    original_create, original_regret = native_run.create_trainer, pyepo.metric.regret

    def regret(model, optmodel, loader):
        if loader is not holder.get("valloader"):
            if not args.validation_only:
                state["test_regret"] = float(original_regret(model, optmodel, loader))
            raise TestReached
        return original_regret(model, optmodel, loader)

    def create_trainer(*pos, **kw):
        kw.update(device=args.device, max_time=args.time_cap)
        trainer = original_create(*pos, **kw)
        trainer.loss_fn = (DXPPLoss if arm.name == "dxpp" else VSJLoss)(trainer.loss_fn, arm)
        holder["trainer"] = trainer
        state["initial_model_sha256"] = model_hash(trainer.net)
        native_step, native_early, native_train = (
            trainer.optimizer.step, trainer.early_stop.step, trainer.train)

        def step(*p, **k):
            result = native_step(*p, **k)
            state["optimizer_steps"] += 1
            return result

        def early(value, epoch, model):
            stop = native_early(value, epoch, model)
            state["validation"].append({
                "epoch": int(epoch), "regret": float(value),
                "best_regret": float(trainer.early_stop.best_val),
                "seconds": time.perf_counter() - holder["train_started"], "stop": bool(stop),
            })
            print(f"VALIDATION {arm.name} seed={args.seed} epoch={epoch} "
                  f"regret={100 * value:.4f}% best={100 * trainer.early_stop.best_val:.4f}% "
                  f"t={state['validation'][-1]['seconds']:.1f}s", flush=True)
            if stop:
                state["stopping_reason"] = "early_stopping"
            return stop

        def train(trainloader, valloader=None):
            holder["valloader"] = valloader
            holder["train_started"] = time.perf_counter()
            net = native_train(trainloader, valloader)
            state["training_seconds"] = time.perf_counter() - holder["train_started"]
            return net

        trainer.optimizer.step, trainer.early_stop.step, trainer.train = step, early, train
        return trainer

    native_args = SimpleNamespace(
        prob="ks", method="projection", num_item=100, feat_dim=5, deg=args.degree, noise=0.0,
        n_train=TRAIN_SIZE, n_val=VAL_SIZE, n_test=TEST_SIZE, epochs=args.epochs,
        batch=BATCH_SIZE, lr=arm.learning_rate, epsilon=EPSILON, fwd_smooth=CURVATURE,
        ni_eta=INJECTION, ni_reg=RIDGE, ni_delta=DELTA, seed=args.seed, hidden=[],
        smoothing=20, n_samples=1, sigma=1.0, threshold=-0.1, no_data_cache=False,
        save_dir=str(out / "native"), data_cache_dir=str(data_dir), grid=[5, 5],
    )
    gp.Model.optimize = optimize
    native_run.create_trainer, pyepo.metric.regret = create_trainer, regret
    try:
        native_run.train(native_args)
        raise RuntimeError("Native entrypoint returned without reaching test scoring")
    except TestReached:
        pass
    finally:
        gp.Model.optimize = original_optimize
        native_run.create_trainer, pyepo.metric.regret = original_create, original_regret

    trainer = holder["trainer"]
    state.setdefault("stopping_reason", "time_cap" if state["training_seconds"] > args.time_cap
                     else "epoch_cap")
    epochs, remainder = divmod(state["optimizer_steps"], steps_per_epoch)
    best = float(trainer.early_stop.best_val)
    state.update(
        best_validation_regret=best, best_validation_regret_percent=100 * best,
        best_epoch=int(trainer.early_stop.best_epoch), epochs_completed=epochs,
        partial_epoch_steps=remainder, wall_seconds=time.perf_counter() - started,
        checkpoint=str(trainer.save_path), test_scored="test_regret" in state,
        data_sha256=hashlib.sha256(next(data_dir.glob(
            f"ks_seed{args.seed}_n*_deg{args.degree}_*items100.npz")).read_bytes()).hexdigest(),
    )
    if not np.isfinite(best):
        raise FloatingPointError("No finite validation regret recorded")
    keys = ("arm", "seed", "best_validation_regret_percent", "best_epoch", "epochs_completed",
            "optimizer_steps", "training_seconds", "wall_seconds", "stopping_reason")
    if state["test_scored"]:
        state["test_regret_percent"] = 100 * state["test_regret"]
        keys += ("test_regret_percent",)
    (out / "result.json").write_text(json.dumps(state, indent=2) + "\n")
    with (out / "result.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(keys)
        writer.writerow([arm.name if k == "arm" else state[k] for k in keys])
    print(f"RESULT {arm.name} seed={args.seed} val_regret={100 * best:.4f}% "
          f"best_epoch={state['best_epoch']} epochs={epochs} "
          f"train_s={state['training_seconds']:.1f} wall_s={state['wall_seconds']:.1f} "
          f"stop={state['stopping_reason']}"
          + (f" test_regret={state['test_regret_percent']:.4f}%" if state["test_scored"] else ""), flush=True)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", choices=sorted(ARMS), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True, help="new directory for this cell")
    parser.add_argument("--device", default="cpu", help="cpu or cuda[:i]")
    parser.add_argument("--time-cap", type=float, default=MAX_SECONDS)
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--degree", type=int, choices=(4, 6, 8), default=8)
    parser.add_argument("--data-dir", type=Path, help="shared data cache; default <out>/data")
    parser.add_argument("--capacity-mu-scale", type=float,
                        help="capacity mu = scale * mu; default 10 (capacity temperature .1 at mu .01)")
    parser.add_argument("--permutation-base", type=int, default=PERMUTATION_BASE,
                        help="shuffled arm: map seed = base + 1000 * seed")
    parser.add_argument("--dxpp-zeta", type=float, help="dXPP's penalty factor zeta; default 10")
    parser.add_argument("--dxpp-delta", type=float, help="dXPP's smoothing delta; default 0.01")
    parser.add_argument("--lr", type=float, help="learning rate; default the arm's")
    parser.add_argument("--validation-only", action="store_true", help="do not score the test split")
    args = parser.parse_args()
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if args.seed < 0 or args.epochs <= 0 or not math.isfinite(args.time_cap) or args.time_cap <= 0:
        parser.error("Seed must be nonnegative and budgets positive and finite")
    run(args)


if __name__ == "__main__":
    main()
