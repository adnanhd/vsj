"""One frozen, H100 portfolio train/validation trial; never evaluate test data.

Public preflight API: ``trainval_module(log_dir) -> ModuleType``. Its
``run_experiment`` has the pinned native signature and an identical AST prefix
through early restoration and ``train_time = time.time() - start_time``. Only
the tail is replaced. The return contains model, early_stopping, history,
train_time, config, args and native_early_stop_count. Close its local logging
handlers with ``module.close_logging()`` when finished.

CLI inputs are --trial NEW --arm-config FILE --seed 0..9 --data-dir PREPARED
--gpu TOKEN --cpus CSV --source-manifest FILE. The manifest is either the exact
portfolio_queue.source_hashes() mapping or {"source_sha256": mapping}. The
controller must launch this in a frozen ROOT without .git, with exactly the
requested H100 visible. No launch, retry, test evaluator or exit.json lives here.

Successful result.json has status=completed, arm, seed, best_validation_regret,
n_epochs_trained, history, training_seconds, optimizer_steps, checkpoint,
checkpoint_sha256, initial_model_sha256, data_sha256, source_sha256,
cuda_device_name, host, cpu_affinity, gpu, solver_status_counts, diagnostics,
test_evaluated=false and test_regret=null. Regret is a ratio, not percent.
configuration.json and best.pt are exclusive writes; progress.json is updated
each native epoch; failure.json is exclusive on failure. No result on failure.
"""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import importlib
import json
import logging
import math
import os
import re
import socket
import sys
import time
import traceback
from collections import Counter
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
if __name__ == "__main__":
    sys.dont_write_bytecode = True
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from benchmarks.pear import portfolio_queue as queue, reproduce
from benchmarks.pear.portfolio_worker import PortfolioFailure, exception_trace, fatal_call, finite_check

NATIVE_PATH = reproduce.UPSTREAM / "experiments/qp/run.py"
PINNED_SOURCE_SHA256 = "7c0a206430b75742d387d6c2258b905621d20b3524ec5666b4bd85f87b2b216d"
PINNED_FUNCTION_SHA256 = {
    "run_experiment": "ae00e24fb37f5382dfa119119e50058bbc8772aacb719bbdd5e830a3d883d456",
    "prepare_data_tensors": "b4a3f3f6c28c33d4444647608643c485c3b38372336f55fd33ab8a22c0ad0bd2",
}
ARM_FIELDS = ("name", "family", "mu", "metric", "prior", "ni", "lr")
TRIAL_SEEDS = tuple(range(10))  # the seeds of Table 5; PEAR's authors use 0-4


def _sha(value):
    return hashlib.sha256(value).hexdigest()


def verify_function_source(source, name):
    """Verify exact original function bytes, not inspect's rewritten filename."""
    nodes = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name]
    if len(nodes) != 1:
        raise PortfolioFailure(f"Expected one pinned {name}")
    digest = _sha(ast.get_source_segment(source, nodes[0]).encode())
    if digest != PINNED_FUNCTION_SHA256[name]:
        raise PortfolioFailure(f"Pinned function source changed: {name}")
    return nodes[0]


class TestSentinel:
    """Shape display only, to preserve native prefix prints without test arrays."""

    def __init__(self, shape=()):
        self.shape = shape

    def _forbidden(self, *args, **kwargs):
        raise PortfolioFailure("Test data are forbidden in portfolio search")

    __len__ = __iter__ = __getitem__ = __array__ = to = _forbidden


def _test_windows(seq, pred, assets):
    return TestSentinel((0, seq, assets)), TestSentinel((0, pred, assets))


def _target(node):
    return ast.unparse(node.targets[0]) if isinstance(node, ast.Assign) and len(node.targets) == 1 else None


def transformed_tree(source, log_dir):
    """Fail closed on source drift, an ambiguous cut, or tensor-construction drift."""
    if _sha(source.encode()) != PINNED_SOURCE_SHA256:
        raise PortfolioFailure("Pinned portfolio run.py SHA256 mismatch")
    for name in PINNED_FUNCTION_SHA256:
        verify_function_source(source, name)
    tree = ast.parse(source)
    run = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run_experiment")
    assignments = [n for n in ast.walk(run) if isinstance(n, ast.Name) and n.id == "train_time" and isinstance(n.ctx, ast.Store)]
    cuts = [i for i, n in enumerate(run.body) if _target(n) == "train_time"]
    if len(assignments) != 1 or len(cuts) != 1:
        raise PortfolioFailure("Expected unique top-level train_time assignment")
    cut = cuts[0]
    if (ast.unparse(run.body[cut]) != "train_time = time.time() - start_time"
            or ast.unparse(run.body[cut - 1]) != "early_stopping.restore(model)"):
        raise PortfolioFailure("Native restoration/time cut changed")
    cut_line = run.body[cut].end_lineno
    # Reuse the exact native checkpoint config expression from the discarded tail.
    results = next(n.value for n in run.body if _target(n) == "results")
    config = next(v for k, v in zip(results.keys, results.values) if isinstance(k, ast.Constant) and k.value == "config")
    tail = ast.parse("return dict(model=model, early_stopping=early_stopping, history=history, "
                     "train_time=train_time, config=None, args=None, "
                     "native_early_stop_count=early_stopping.counter)").body[0]
    for kw in tail.value.keywords:
        if kw.arg == "config":
            kw.value = copy.deepcopy(config)
        elif kw.arg == "args":
            kw.value = ast.Dict(keys=[ast.Constant(a.arg) for a in run.args.args],
                                values=[ast.parse("str(device)", mode="eval").body if a.arg == "device"
                                        else ast.Name(a.arg, ast.Load()) for a in run.args.args])
    run.body = run.body[:cut + 1] + [tail]
    prepare = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "prepare_data_tensors")
    replacements = {
        "test_data": "__TestSentinel()",
        "(X_test, y_test)": "__test_windows(seq_len, pred_len, n_assets)",
        "test_daily_returns": "__TestSentinel()",
    }
    found = Counter()
    for node in prepare.body:
        target = _target(node)
        if target in replacements:
            node.value = ast.parse(replacements[target], mode="eval").body
            found[target] += 1
    if found != Counter({key: 1 for key in replacements}):
        raise PortfolioFailure("Unexpected native test tensor construction")
    logs = [n for n in tree.body if _target(n) == "LOG_DIR"]
    if len(logs) != 1:
        raise PortfolioFailure("Expected one native logging directory")
    logs[0].value = ast.Constant(str(Path(log_dir).resolve()))
    # No CLI or native entrypoint is executable in the returned module.
    tree.body = [n for n in tree.body if not (isinstance(n, ast.FunctionDef) and n.name == "main")
                 and not (isinstance(n, ast.If) and "__name__" in ast.unparse(n.test))]
    ast.fix_missing_locations(tree)
    transformed = ast.unparse(tree)
    return tree, {
        "original_source_sha256": PINNED_SOURCE_SHA256,
        "original_function_sha256": dict(PINNED_FUNCTION_SHA256),
        "transformed_source_sha256": _sha(transformed.encode()),
        "transformed_run_sha256": _sha(ast.unparse(run).encode()),
        "cut_line": cut_line,
        "test_tensors_built": False,
    }


def trainval_module(log_dir) -> ModuleType:
    """Compile the pinned native module in memory, without importing its runner."""
    source = NATIVE_PATH.read_bytes().decode("utf-8")
    tree, audit = transformed_tree(source, log_dir)
    module = ModuleType("pear_portfolio_trainval")
    module.__file__ = str(NATIVE_PATH)
    module.__dict__.update(__TestSentinel=TestSentinel, __test_windows=_test_windows)
    logger = logging.Logger(module.__name__)

    def configure(**kwargs):
        logger.setLevel(kwargs["level"])
        formatter = logging.Formatter(kwargs["format"], kwargs["datefmt"])
        for handler in kwargs["handlers"]:
            handler.setFormatter(formatter)
            logger.addHandler(handler)

    def close_logging():
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
            handler.close()

    old_path = sys.path[:]
    sys.path[:0] = [str(reproduce.UPSTREAM), str(reproduce.UPSTREAM / "pkg")]
    try:
        with patch.object(logging, "basicConfig", configure), patch.object(sys, "dont_write_bytecode", True):
            exec(compile(tree, str(NATIVE_PATH), "exec"), module.__dict__)
    except BaseException:
        close_logging()
        raise
    finally:
        sys.path[:] = old_path
    module.logger = logger
    module.close_logging = close_logging
    module.source_audit = audit
    return module


def arm_record(arm):
    """Structural checks also support SimpleNamespace arms in CPU preflights."""
    record = {name: getattr(arm, name) for name in ARM_FIELDS}
    if (not isinstance(record["name"], str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", record["name"]) is None
            or record["family"] not in ("pear", "matched", "native", "vjp")
            or any(not isinstance(record[key], str) or not record[key] for key in ("metric", "prior"))):
        raise PortfolioFailure("Invalid portfolio arm identity")
    for key in ("mu", "ni", "lr"):
        if isinstance(record[key], bool) or not isinstance(record[key], (int, float)) or not math.isfinite(record[key]):
            raise PortfolioFailure(f"Invalid arm {key}")
    if record["mu"] < 0 or record["lr"] <= 0 or record["ni"] < 0:
        raise PortfolioFailure("Arm lr must be positive; mu/ni must be nonnegative")
    if record["family"] in ("pear", "matched") and (record["lr"] != .001 or record["ni"] != 0):
        raise PortfolioFailure("Fixed PEAR/matched baseline requires lr=.001 and ni=0")
    if record["family"] in ("pear", "matched") and (record["mu"] != 0 or record["metric"] != "covariance"
                                                    or record["prior"] != "covariance"):
        raise PortfolioFailure("PEAR/matched requires mu=0 and covariance metric/prior")
    if record["family"] != "native" and record["ni"] != 0:
        raise PortfolioFailure("NI is only allowed for the explicit native hybrid")
    if record["family"] == "vjp" and record["prior"] != "covariance":
        raise PortfolioFailure("VJP requires its unused prior to be covariance")
    return record


def native_arguments(arm, seed, trial, data_path):
    record = arm_record(arm)
    if type(seed) is not int or seed not in TRIAL_SEEDS:
        raise PortfolioFailure("Only seeds 0-9 are allowed")
    return dict(method="projection_batch", seed=seed, save_dir=str(trial), data_path=str(data_path),
                seq_len=63, pred_len=21, train_ratio=.7, val_ratio=.1, n_epochs=100,
                batch_size=64, lr=record["lr"], patience=10, risk_aversion=2.,
                device="cuda", projection_backend="qpth")


def expected_config(arm):
    return dict(seq_len=63, pred_len=21, n_epochs=100, batch_size=64, lr=arm_record(arm)["lr"],
                patience=10, n_assets=89, projection_backend=None)


def model_sha256(state_dict):
    """Deterministic tensor-byte hash, with no serialization or RNG consumption."""
    digest = hashlib.sha256()
    for key, tensor in sorted(state_dict.items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(json.dumps([key, str(value.dtype), list(value.shape)]).encode() + b"\0")
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def _progress(trial, state):
    path = Path(trial) / ".progress.json.tmp"
    reproduce.write_json(path, state)
    os.replace(path, Path(trial) / "progress.json")


@contextmanager
def loss_injection(module, arm):
    """PEAR calls the original class; all other arms wrap that exact instance."""
    arm_record(arm)
    original = module.ProjectionLossTorch
    if arm.family == "pear":
        yield
        return
    from benchmarks.pear.portfolio_vsj import PortfolioVSJLoss

    def constructor(*args, **kwargs):
        return PortfolioVSJLoss(original(*args, **kwargs), arm)

    with patch.object(module, "ProjectionLossTorch", constructor):
        yield


@contextmanager
def trainval_guards(module, arm, torch, np, gp, pd, osqp, solvers, state, trial, data, data_path):
    """Observations only on valid calls; fatal before any native numerical fallback."""
    check = finite_check(torch, np)
    counts = state.setdefault("counts", Counter())
    statuses = state.setdefault("solver_status_counts", {"gurobi": Counter(), "osqp": Counter()})
    state.setdefault("epochs", [])
    state.setdefault("dataset_loads", [])
    expected_path = Path(data_path).resolve()
    originals = dict(oracle=solvers.OracleSolver.forward, optimize=gp.Model.optimize,
                     osqp=osqp.OSQP.solve, csv=pd.read_csv, prepare=module.prepare_data_tensors,
                     precompute=module.precompute_oracle, init=module.DLinear.__init__,
                     forward=module.DLinear.forward, step=module.EarlyStopping.step,
                     restore=module.EarlyStopping.restore, adam=torch.optim.Adam.step,
                     adam_init=torch.optim.Adam.__init__, clip=torch.nn.utils.clip_grad_norm_)
    arrays = {}
    phase = "validation"

    def counted(label, function):
        def call(*args, **kwargs):
            check((args, kwargs))
            result = fatal_call(label, function, check)(*args, **kwargs)
            counts[label] += 1
            return result
        return call

    def optimize(self, *args, **kwargs):
        self.setParam("Threads", 1)
        result = originals["optimize"](self, *args, **kwargs)
        statuses["gurobi"][str(self.Status)] += 1
        if self.Status != gp.GRB.OPTIMAL:
            raise PortfolioFailure(f"Nonoptimal Gurobi status: {self.Status}")
        return result

    def osqp_solve(self, *args, **kwargs):
        result = originals["osqp"](self, *args, **kwargs)
        status = result.info.status_val
        statuses["osqp"][str(status)] += 1
        if status not in (1, 2, 7) or result.x is None or result.y is None:
            raise PortfolioFailure(f"Invalid OSQP result: {result.info.status}")
        check((result.x, result.y))
        if result.x.size == 0 or result.y.size == 0:
            raise PortfolioFailure("Empty OSQP solution")
        return result

    def oracle(self, mu, L):
        check((mu, L))
        result = originals["oracle"](self, mu, L)
        check(result)
        if result.numel() == 0 or not (result.sum(dim=-1) > 0).all().item():
            raise PortfolioFailure("Empty/zero oracle portfolio")
        samples = 1 if mu.ndim == 1 else mu.shape[0]
        if result.shape != mu.shape:
            raise PortfolioFailure("Oracle result shape mismatch")
        counts["oracle_forward"] += 1
        counts[f"oracle_samples_{phase}"] += samples
        return result

    def read_csv(path, *args, **kwargs):
        if (state["dataset_loads"] or Path(path).resolve() != expected_path
                or reproduce.sha256(path) != data["normalized_sha256"]):
            raise PortfolioFailure("Unexpected/repeated/changed dataset load")
        result = originals["csv"](path, *args, **kwargs)
        if list(result.columns) != ["Date", *data["asset_columns"]] or len(result) != data["rows"]:
            raise PortfolioFailure("Native dataset shape/header mismatch")
        check(result.drop(columns=["Date"]).to_numpy(dtype=np.float32))
        if reproduce.sha256(path) != data["normalized_sha256"]:
            raise PortfolioFailure("Dataset changed during load")
        state["dataset_loads"].append({"path": str(expected_path), "sha256": data["normalized_sha256"]})
        return result

    def prepare(*args, **kwargs):
        result = originals["prepare"](*args, **kwargs)
        if arrays or result["n_assets"] != 89:
            raise PortfolioFailure("Repeated tensor setup or wrong asset count")
        state["data_shapes"] = {}
        for split in ("train", "val"):
            X, y = result[split]
            n = data["splits"]["rolling_windows"][split]
            if n <= 0 or tuple(X.shape) != (n, 63, 89) or tuple(y.shape) != (n, 21, 89):
                raise PortfolioFailure(f"Wrong/empty {split} windows")
            check((X, y))
            arrays[split] = (X, y)
            state["data_shapes"][split] = [list(X.shape), list(y.shape)]
        if not all(isinstance(v, TestSentinel) for v in (*result["test"], result["test_daily_returns"])):
            raise PortfolioFailure("Test tensors must not exist")
        return result

    def precompute(X, y, *args, **kwargs):
        nonlocal phase
        split = "train" if counts["precompute_calls"] == 0 else "val"
        if counts["precompute_calls"] >= 2 or X is not arrays[split][0] or y is not arrays[split][1]:
            raise PortfolioFailure("Oracle precompute is train then validation only")
        phase = f"precompute_{split}"
        try:
            result = originals["precompute"](X, y, *args, **kwargs)
        finally:
            phase = "validation"
        check(result)
        if result.shape != (len(X),):
            raise PortfolioFailure("Incomplete oracle precomputation")
        counts["precompute_calls"] += 1
        return result

    def init(self, *args, **kwargs):
        originals["init"](self, *args, **kwargs)
        if "initial_model_sha256" in state:
            raise PortfolioFailure("Repeated model initialization")
        check(self.state_dict())
        state["initial_model_sha256"] = model_sha256(self.state_dict())

    def forward(self, X, *args, **kwargs):
        if args or kwargs or tuple(X.shape[1:]) != (63, 89) or X.shape[0] == 0:
            raise PortfolioFailure("Unexpected model input/test prediction request")
        result = counted("model_forward", originals["forward"])(self, X)
        if tuple(result.shape) != (len(X), 21, 89):
            raise PortfolioFailure("Unexpected model prediction shape")
        if result.requires_grad:
            result.register_hook(lambda gradient: check(gradient) or gradient)
        return result

    def early_step(self, value, epoch, model):
        check((value, model.state_dict()))
        stop = originals["step"](self, value, epoch, model)
        check(self.best_state)
        frame = sys._getframe(1)
        if frame.f_code is not module.run_experiment.__code__ or epoch != len(state["epochs"]):
            raise PortfolioFailure("Early stopping must be called once per native epoch")
        check(frame.f_locals["history"])
        event = {"epoch_zero_based": epoch, "validation_regret": value,
                 "train_loss": frame.f_locals["history"]["train_loss"][-1],
                 "best_epoch_zero_based": self.best_epoch, "best_validation_regret": self.best_val,
                 "best_model_sha256": model_sha256(self.best_state), "native_early_stop_count": self.counter,
                 "stop": bool(stop), "optimizer_steps": counts["optimizer_step"],
                 "lr": [g["lr"] for g in frame.f_locals["optimizer"].param_groups]}
        state["epochs"].append(event)
        _progress(trial, state)
        return stop

    def restore(self, model):
        if not self.best_state:
            raise PortfolioFailure("Missing best-validation model")
        originals["restore"](self, model)
        check(model.state_dict())
        if model_sha256(model.state_dict()) != model_sha256(self.best_state):
            raise PortfolioFailure("Native best state was not restored")
        counts["model_restore"] += 1

    def adam_init(self, *args, **kwargs):
        if kwargs != {"lr": arm.lr}:
            raise PortfolioFailure("Unexpected native Adam configuration")
        return originals["adam_init"](self, *args, **kwargs)

    def adam(self, *args, **kwargs):
        parameters = [p for group in self.param_groups for p in group["params"]]
        check((parameters, [p.grad for p in parameters], list(self.state.values())))
        result = originals["adam"](self, *args, **kwargs)
        check((parameters, list(self.state.values())))
        counts["optimizer_step"] += 1
        return result

    def clip(parameters, *args, **kwargs):
        parameters = list(parameters)
        if args != (1.0,) or kwargs or not any(p.grad is not None for p in parameters):
            raise PortfolioFailure("Unexpected clipping configuration/missing gradients")
        check([p.grad for p in parameters])
        result = originals["clip"](parameters, *args, **kwargs)
        check((result, [p.grad for p in parameters]))
        counts["gradient_clip"] += 1
        return result

    # Trace exceptions at their origin before OracleSolver's broad fallback.
    trace = exception_trace({originals["oracle"].__code__, solvers.OracleSolver.__init__.__code__})
    with ExitStack() as stack:
        def replace(obj, name, value):
            stack.enter_context(patch.object(obj, name, value))
        for obj, name, fn in ((gp.Model, "optimize", optimize), (osqp.OSQP, "solve", osqp_solve),
                              (pd, "read_csv", read_csv), (solvers.OracleSolver, "forward", oracle),
                              (module, "prepare_data_tensors", prepare), (module, "precompute_oracle", precompute),
                              (module.DLinear, "__init__", init), (module.DLinear, "forward", forward),
                              (module.EarlyStopping, "restore", restore), (torch.optim.Adam, "step", adam),
                              (torch.optim.Adam, "__init__", adam_init), (torch.nn.utils, "clip_grad_norm_", clip)):
            replace(obj, name, fatal_call(name, fn))
        # Keep this wrapper directly called by run_experiment for history capture.
        replace(module.EarlyStopping, "step", early_step)
        for obj, name, label in ((torch.linalg, "cholesky", "cholesky"), (torch.linalg, "solve", "linear_solve"),
                                 (torch, "cholesky_solve", "cholesky_solve"), (torch, "nan_to_num", "nan_to_num"),
                                 (np, "nan_to_num", "np_nan_to_num"),
                                 (solvers.ProjectionLossTorch, "forward", "projection_loss"),
                                 (solvers, "_projection_backward", "projection_backward"),
                                 (module, "compute_stats_vectorized", "compute_stats"),
                                 (module, "calculate_utility", "utility")):
            replace(obj, name, counted(label, getattr(obj, name)))
        old_trace = sys.gettrace()
        sys.settrace(trace)
        try:
            yield
        finally:
            sys.settrace(old_trace)


def validate_outcome(outcome, arm, state, data, torch, np):
    check = finite_check(torch, np)
    history, early = outcome["history"], outcome["early_stopping"]
    epochs = len(history["train_loss"])
    if (not 1 <= epochs <= 100 or len(history["val_loss"]) != epochs
            or len(state["epochs"]) != epochs or outcome["config"] != expected_config(arm)
            or early.best_val != min(history["val_loss"]) or early.best_epoch != history["val_loss"].index(early.best_val)
            or outcome["native_early_stop_count"] != early.counter or outcome["train_time"] <= 0):
        raise PortfolioFailure("Invalid native training/validation history")
    if epochs < 100 and early.counter != 10:
        raise PortfolioFailure("Training ended before native stopping rule")
    check((history, outcome["train_time"], early.best_val, outcome["model"].state_dict(), early.best_state))
    if model_sha256(outcome["model"].state_dict()) != model_sha256(early.best_state):
        raise PortfolioFailure("Final model is not the restored best state")
    ntrain, nval = (data["splits"]["rolling_windows"][key] for key in ("train", "val"))
    steps = math.ceil(ntrain / 64) * epochs
    expected = {"precompute_calls": 2, "oracle_samples_precompute_train": ntrain,
                "oracle_samples_precompute_val": nval, "oracle_samples_validation": nval * epochs,
                "optimizer_step": steps, "gradient_clip": steps, "model_restore": 1,
                "model_forward": steps + math.ceil(nval / 64) * epochs}
    if len(state["dataset_loads"]) != 1 or any(state["counts"].get(k) != v for k, v in expected.items()):
        raise PortfolioFailure("Incomplete train/validation stages or optimizer steps")
    gurobi = state["solver_status_counts"]["gurobi"]
    osqp_counts = state["solver_status_counts"]["osqp"]
    if (dict(gurobi) != {"2": ntrain + nval * (epochs + 1)} or not osqp_counts
            or not set(osqp_counts) <= {"1", "2", "7"} or sum(osqp_counts.values()) != ntrain * epochs):
        raise PortfolioFailure("Missing/invalid solver status counts")


def save_checkpoint(trial, outcome, arm, seed, torch, np):
    """Exactly one native-compatible checkpoint, with separate arm metadata."""
    early, model = outcome["early_stopping"], outcome["model"]
    if (outcome["config"] != expected_config(arm) or not early.best_state
            or model_sha256(model.state_dict()) != model_sha256(early.best_state)):
        raise PortfolioFailure("Checkpoint configuration/restored best state mismatch")
    value = dict(model_state_dict=model.state_dict(), config=outcome["config"], seed=seed,
                 risk_aversion=2., method="projection_batch", best_epoch=early.best_epoch,
                 best_val_loss=early.best_val, arm=arm_record(arm), test_evaluated=False)
    finite_check(torch, np)(value)
    path = Path(trial) / "best.pt"
    with path.open("xb") as handle:
        torch.save(value, handle)
    return str(path), reproduce.sha256(path)


def verify_sources(manifest):
    if (ROOT / ".git").exists():
        raise PortfolioFailure("Run only from a frozen ROOT without .git")
    expected = manifest.get("source_sha256", manifest)
    if not isinstance(expected, dict) or not expected or expected != queue.source_hashes():
        raise PortfolioFailure("Frozen source manifest mismatch")
    for name in expected:
        if not (ROOT / name).resolve().is_relative_to(ROOT) or Path(name).is_absolute():
            raise PortfolioFailure("Source manifest escapes frozen ROOT")
    if expected.get(str(NATIVE_PATH.relative_to(ROOT))) != PINNED_SOURCE_SHA256:
        raise PortfolioFailure("Manifest does not bind pinned portfolio source")
    return expected


def checked_resources(torch, gpu, cpus):
    if (not isinstance(gpu, str) or re.fullmatch(r"(?:[0-9]+|GPU-[A-Fa-f0-9-]+)", gpu) is None
            or os.environ.get("CUDA_VISIBLE_DEVICES") != gpu):
        raise PortfolioFailure("Require exactly the requested visible GPU token")
    if (not cpus or len(set(cpus)) != len(cpus) or any(type(cpu) is not int or cpu < 0 for cpu in cpus)
            or not set(cpus) <= os.sched_getaffinity(0)):
        raise PortfolioFailure("CPU affinity must be a nonempty subset of the inherited allocation")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise PortfolioFailure("Requires one visible H100; no CPU fallback")
    name = torch.cuda.get_device_name(0)
    if "H100" not in name:
        # The reported runs used an H100. Other GPUs run the same code; timings and
        # numerical roundoff can differ, so the device is recorded in the result.
        print(f"WARNING: running on {name}; the reported results used an H100", flush=True)
    os.sched_setaffinity(0, cpus)
    return name


def run_trial(options):
    """Production entry; import config/loss lazily so the AST API stays standalone."""
    trial = options.trial.resolve()
    trial.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    state = dict(status="running", seed=options.seed, gpu=options.gpu, host=socket.gethostname(),
                 test_evaluated=False, test_regret=None, counts=Counter(), epochs=[], dataset_loads=[],
                 solver_status_counts={"gurobi": Counter(), "osqp": Counter()})
    module = None
    try:
        manifest_path, arm_path = options.source_manifest.resolve(), options.arm_config.resolve()
        manifest_hash, arm_hash = reproduce.sha256(manifest_path), reproduce.sha256(arm_path)
        source = verify_sources(queue.read_json(manifest_path))
        from benchmarks.pear import portfolio_search_config as policy
        arm = policy.PortfolioArm(**queue.read_json(arm_path))
        # Support the requested public name and the policy module's current name.
        validator = getattr(policy, "validate_arm", None)
        if validator is None:
            validator = policy.validate_search_arm
        validator(arm)
        state["arm"] = arm_record(arm)
        data_dir = options.data_dir.resolve()
        data = queue.verify_data(data_dir)
        if data["n_assets"] != 89:
            raise PortfolioFailure("Expected 89 assets")
        data_manifest_hash = reproduce.sha256(data_dir / "manifest.json")
        args = native_arguments(arm, options.seed, trial, data_dir / "normalized.csv")
        if re.fullmatch(r"[0-9]+(?:,[0-9]+)*", options.cpus) is None:
            raise PortfolioFailure("Invalid CPU CSV")
        cpus = [int(cpu) for cpu in options.cpus.split(",")]
        os.environ.update(queue.THREAD_ENV)
        sys.dont_write_bytecode = True
        import numpy as np
        import pandas as pd
        import torch
        import gurobipy as gp
        import osqp

        state["cuda_device_name"] = checked_resources(torch, options.gpu, cpus)
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        state.update(cpu_affinity=sorted(os.sched_getaffinity(0)), torch_threads=torch.get_num_threads(),
                     torch_interop_threads=torch.get_num_interop_threads(), gurobi_threads=1,
                     data_sha256=data["normalized_sha256"], user_original_sha256=data["user_original_sha256"],
                     source_sha256=source, source_manifest_sha256=manifest_hash, arm_config_sha256=arm_hash)
        module = trainval_module(trial / "native_logs")
        solvers = importlib.import_module("experiments.qp.solvers")
        for name in ("models", "solvers"):
            imported = importlib.import_module(f"experiments.qp.{name}")
            if Path(imported.__file__).resolve() != reproduce.UPSTREAM / f"experiments/qp/{name}.py":
                raise PortfolioFailure("Imported portfolio module is outside frozen source")
        state["source_transform"] = module.source_audit
        reproduce.write_json(trial / "configuration.json", {**state, "args": args, "config": expected_config(arm),
                             "data_manifest_sha256": data_manifest_hash, "paper_data_verified": False,
                             "data_provenance": data["provenance"]})
        _progress(trial, state)
        with trainval_guards(module, arm, torch, np, gp, pd, osqp, solvers, state, trial, data, data_dir / "normalized.csv"):
            with loss_injection(module, arm):
                outcome = module.run_experiment(**args)
        if outcome["args"] != args:
            raise PortfolioFailure("Native argument capture mismatch")
        validate_outcome(outcome, arm, state, data, torch, np)

        def verify_after():
            if (reproduce.sha256(manifest_path) != manifest_hash or reproduce.sha256(arm_path) != arm_hash
                    or verify_sources(queue.read_json(manifest_path)) != source
                    or queue.verify_data(data_dir) != data
                    or reproduce.sha256(data_dir / "manifest.json") != data_manifest_hash):
                raise PortfolioFailure("Source/config/data changed during training")

        verify_after()
        checkpoint, digest = save_checkpoint(trial, outcome, arm, options.seed, torch, np)
        verify_after()
        state.update(status="completed", best_validation_regret=outcome["early_stopping"].best_val,
                     best_epoch_zero_based=outcome["early_stopping"].best_epoch,
                     native_early_stop_count=outcome["native_early_stop_count"],
                     n_epochs_trained=len(outcome["history"]["train_loss"]), history=outcome["history"],
                     training_seconds=outcome["train_time"], optimizer_steps=state["counts"]["optimizer_step"],
                     checkpoint=checkpoint, checkpoint_sha256=digest, config=outcome["config"],
                     diagnostics={"test_tensors_built": False, "test_predictions": 0,
                                  "osqp_iteration_limit_retained": True, "covariance_gradient": "native None",
                                  "native_precomputation": ["train", "val"], "hidden_fallbacks": False},
                     wall_seconds=time.monotonic() - started)
        _progress(trial, state)
        reproduce.write_json(trial / "result.json", state)
        return state
    except BaseException as error:
        state.update(status="failed", error={"type": type(error).__name__, "message": str(error),
                                            "traceback": traceback.format_exc()},
                     wall_seconds=time.monotonic() - started)
        reproduce.write_json(trial / "failure.json", state)
        _progress(trial, state)
        raise
    finally:
        if module is not None:
            module.close_logging()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", type=Path, required=True)
    parser.add_argument("--arm-config", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=TRIAL_SEEDS, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--cpus", required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    return run_trial(parser.parse_args(argv))


if __name__ == "__main__":
    main()