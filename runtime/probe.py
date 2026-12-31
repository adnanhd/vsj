"""Per-batch phase timings and peak memory of one training cell of Table 21.

The training loop of the benchmark's own pipeline runs unchanged and is wrapped at run time. Per batch: predictor
forward, decision-layer forward, decision-layer backward (from the start of backward until the gradient of the
predicted costs is complete, plus any backward the training step runs itself), predictor backward and optimizer step,
the complete step, its process CPU time, the peak resident set size, the 1-min load average, the gap since the previous
batch ended (data loading, the loop's own bookkeeping) and a CRC32 of the predictor's input. The first --warmup
batches stay in batches.csv and out of summary.csv. Linux only (peak RSS is read from /proc).

usage: python probe.py {knapsack,pear,tsp,matching} --config CONFIG --out DIR --seed S [--warmup 5] [--batches 40]
       [--data DIR] [--cell KEY --arm ARM]
CONFIG is the cell's configuration as its pipeline reads it: a testknapsack.py config.json, a configs/knapsack/*.json
arm of pear/, or the config of a tsp_rows.json or matching_rows.json entry.
"""
import argparse
import csv
import json
import os
import platform
import socket
import statistics
import sys
import time
import warnings
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GB = float(1 << 30)
PHASES = ("pred_fwd_ms", "layer_fwd_ms", "layer_bwd_ms", "inner_bwd_ms", "pred_bwd_ms", "opt_ms",
          "pred_bwd_opt_ms", "other_ms", "step_ms", "step_cpu_ms", "gap_ms")
BATCH_FIELDS = (("batch", "timed", "batch_size", "input_crc32") + PHASES
                + ("rss_start_gb", "peak_rss_gb", "load1", "cost_grad_hooks"))
SUMMARY_FIELDS = (("cell", "arm", "pipeline", "model", "seed", "batches", "warmup", "batch_size", "diffcp_jobs")
                  + PHASES + ("rss_start_gb", "peak_rss_gb", "load1_mean", "load1_min", "load1_max", "nproc",
                              "missing_cost_grad", "inputs_crc32", "host", "started", "finished"))


class StopProbe(Exception):
    """Raised after the last batch to leave the pipeline's training loop."""


def status_kb(key):
    """One field of /proc/self/status, in kB."""
    with open("/proc/self/status") as fh:
        for line in fh:
            name, _, value = line.partition(":")
            if name == key:
                return int(value.split()[0])
    raise KeyError(key)


def reset_peak_rss():
    """Set VmHWM back to the current RSS (Linux >= 4.0)."""
    with open("/proc/self/clear_refs", "w") as fh:
        fh.write("5")


def crc32(tensor):
    """CRC32 of a tensor's bytes, to check that two cells train on the same batches."""
    import numpy as np
    return zlib.crc32(np.ascontiguousarray(tensor.detach().cpu().numpy()).view(np.uint8)) & 0xFFFFFFFF


class Probe:
    """Phase boundaries of one step at a time; every hook is inert outside a step."""

    def __init__(self, warmup, batches, cost_from):
        """
        Args:
            warmup: leading batches recorded but left out of the summary.
            batches: timed batches after the warm-up.
            cost_from: "predictor" hooks the predicted costs at the predictor's output, "layer" at the first tensor
                argument of the decision layer that requires a gradient.
        """
        self.warmup, self.total, self.cost_from = warmup, warmup + batches, cost_from
        self.rows, self.cur, self.region = [], None, None
        self.layer_depth = self.grad_depth = 0
        self.p0 = self.s0 = self.last_end = None

    @property
    def done(self):
        return len(self.rows) >= self.total

    def begin(self, batch_size, inputs=None):
        crc = "%08x" % crc32(inputs) if inputs is not None else ""
        reset_peak_rss()
        rss, load = status_kb("VmRSS"), os.getloadavg()[0]
        self.cur = dict(batch_size=batch_size, crc=crc, pred_fwd=0.0, layer_fwd=0.0, inner_bwd=0.0, b0=None,
                        h=None, hooks=0, b1=None, o0=None, rss0=rss, load1=load)
        self.region = "forward"
        self.cur["cpu0"] = time.process_time()
        self.cur["t0"] = time.perf_counter()

    def predictor(self, module):
        module.register_forward_pre_hook(self._predictor_pre)
        module.register_forward_hook(self._predictor_post)

    def _predictor_pre(self, module, args):
        if self.region == "forward":
            self.p0 = time.perf_counter()

    def _predictor_post(self, module, args, output):
        if self.region == "forward" and self.p0 is not None:
            self.cur["pred_fwd"] += time.perf_counter() - self.p0
            self.p0 = None
            if self.cost_from == "predictor":
                self.watch_cost(output)

    def watch_cost(self, tensor):
        if getattr(tensor, "requires_grad", False):
            tensor.register_hook(self._cost_ready)

    def _cost_ready(self, grad):
        if self.region == "backward":
            self.cur["h"] = time.perf_counter()
            self.cur["hooks"] += 1

    def layer_module(self, module):
        module.register_forward_pre_hook(lambda m, args: self._layer_enter(args))
        module.register_forward_hook(lambda m, args, output: self._layer_exit())

    def layer_callable(self, fn):
        def timed(*args, **kwargs):
            self._layer_enter(args)
            try:
                return fn(*args, **kwargs)
            finally:
                self._layer_exit()
        return timed

    def _layer_enter(self, args):
        if self.region != "forward":
            return
        if self.layer_depth == 0:
            if self.cost_from == "layer":
                self.watch_cost(next((x for x in args if getattr(x, "requires_grad", False)), None))
            self.s0 = time.perf_counter()
        self.layer_depth += 1

    def _layer_exit(self):
        if self.region != "forward" or self.layer_depth == 0:
            return
        self.layer_depth -= 1
        if self.layer_depth == 0:
            self.cur["layer_fwd"] += time.perf_counter() - self.s0

    def time_inner_backward(self, torch):
        """Count the torch.autograd.grad calls a training step makes itself as decision-layer backward."""
        native = torch.autograd.grad

        def grad(*args, **kwargs):
            timed = self.region == "forward" and self.layer_depth == 0 and self.grad_depth == 0
            self.grad_depth += 1
            start = time.perf_counter()
            try:
                return native(*args, **kwargs)
            finally:
                self.grad_depth -= 1
                if timed:
                    self.cur["inner_bwd"] += time.perf_counter() - start
        torch.autograd.grad = grad

    def watch_backward(self, loss):
        """Mark the start of backward when the loss's own gradient is seeded."""
        if getattr(loss, "requires_grad", False):
            loss.register_hook(lambda grad: self.backward_start())

    def backward_start(self):
        if self.region == "forward":
            self.cur["b0"] = time.perf_counter()
            self.region = "backward"

    def backward_end(self):
        if self.region == "backward":
            self.cur["b1"] = time.perf_counter()

    def opt_start(self):
        if self.cur is not None:
            self.cur["o0"] = time.perf_counter()
            self.region = "opt"

    def opt_end(self):
        if self.cur is None:
            return
        o1, cpu1 = time.perf_counter(), time.process_time()
        self.rows.append(self._row(o1, cpu1, status_kb("VmHWM")))
        self.cur, self.region, self.last_end = None, None, o1

    def wrap_step(self, step):
        """The optimizer's step between the step marks; raises StopProbe after the last batch."""
        def timed(*args, **kwargs):
            self.opt_start()
            result = step(*args, **kwargs)
            self.opt_end()
            if self.done:
                raise StopProbe
            return result
        return timed

    def _row(self, o1, cpu1, peak_kb):
        c, nan = self.cur, float("nan")
        t0, b0, h, o0 = c["t0"], c["b0"], c["h"], c["o0"]
        b1 = c["b1"] if c["b1"] is not None else o0
        layer_bwd = h - b0 + c["inner_bwd"] if h is not None and b0 is not None else nan
        pred_bwd = b1 - h if h is not None else nan
        pred_bwd_opt = o1 - h if h is not None else nan
        step = o1 - t0
        other = step - c["pred_fwd"] - c["layer_fwd"] - layer_bwd - pred_bwd_opt
        n = len(self.rows)
        gap = t0 - self.last_end if self.last_end is not None else nan
        values = (c["pred_fwd"], c["layer_fwd"], layer_bwd, c["inner_bwd"], pred_bwd, o1 - o0, pred_bwd_opt, other,
                  step, cpu1 - c["cpu0"], gap)
        row = dict(batch=n, timed=int(n >= self.warmup), batch_size=c["batch_size"], input_crc32=c["crc"])
        row.update({k: 1e3 * v for k, v in zip(PHASES, values)})
        row.update(rss_start_gb=c["rss0"] * 1024 / GB, peak_rss_gb=peak_kb * 1024 / GB, load1=c["load1"],
                   cost_grad_hooks=c["hooks"])
        return row


def one_thread_diffcp(a):
    """Run diffcp's batch solves in one thread; its default, -1, is a pool of min(batch, cpu_count) threads."""
    try:
        import diffcp
    except ImportError:
        return

    def single(native, keys):
        def call(*args, **kwargs):
            kwargs.update({k: a.diffcp_jobs for k in keys})
            a.applied_diffcp_jobs = a.diffcp_jobs
            return native(*args, **kwargs)
        return call
    diffcp.solve_and_derivative_batch = single(diffcp.solve_and_derivative_batch,
                                               ("n_jobs_forward", "n_jobs_backward"))
    if hasattr(diffcp, "solve_only_batch"):
        diffcp.solve_only_batch = single(diffcp.solve_only_batch, ("n_jobs_forward",))


def run_knapsack(a, probe):
    """testknapsack.py's model, data and optimizer for one seed; then zero_grad, training_step, backward, step, the
    loop of Lightning without its callbacks and logging."""
    kdir = ROOT / "knapsack" / "Knapsack"
    driver = kdir / "testknapsack.py"
    text, cut = driver.read_text(), "_cli, _ = parser.parse_known_args()"
    if text.count(cut) != 1:
        raise RuntimeError("testknapsack.py changed: %r not found once" % cut)
    sys.path[:0] = [str(kdir), str(kdir.parent), str(ROOT)]
    g = {"__name__": "testknapsack", "__file__": str(driver)}
    exec(compile(text[:text.index(cut)], str(driver), "exec"), g)  # the driver's imports, parser and seed_all
    import torch
    cfg = json.loads(a.config.read_text())
    if not (isinstance(cfg, list) and len(cfg) == 1):
        raise ValueError("expected one parameter set in %s" % a.config)
    args = g["parser"].parse_args(["--runs-root", str(a.out)], namespace=argparse.Namespace(**cfg[0]))
    kw = vars(args)
    name, capacity = kw.pop("model"), kw.pop("capacity")
    torch.use_deterministic_algorithms(True)
    g["seed_all"](a.seed)
    gen = torch.Generator()
    gen.manual_seed(a.seed)
    data = g["KnapsackDataModule"](capacity=capacity, batch_size=kw["batch_size"], generator=gen, seed=a.seed,
                                   num_workers=0)  # batches load in this process, between steps
    model = g[name](data.weights, capacity, data.n_items, seed=a.seed, **kw)

    probe.predictor(model.model)
    layer = getattr(model, "layer", None)
    if isinstance(layer, torch.nn.Module):
        probe.layer_module(layer)
    elif callable(layer):
        model.layer = probe.layer_callable(layer)
    elif isinstance(getattr(model, "comblayer", None), torch.nn.Module):
        probe.layer_module(model.comblayer)
    elif name == "STE":
        function = sys.modules["Table2.row1_ste"]._StraightThrough
        function.forward = staticmethod(probe.layer_callable(function.forward))
    else:
        raise RuntimeError("no decision layer found on %s" % name)
    probe.time_inner_backward(torch)
    warnings.filterwarnings("ignore", message="You are trying to")

    optimizer = model.configure_optimizers()
    if isinstance(optimizer, dict):
        optimizer = optimizer["optimizer"]
    model.train()
    loader = data.train_dataloader()
    while not probe.done:
        for index, batch in enumerate(loader):
            probe.begin(len(batch[0]), batch[0])
            optimizer.zero_grad()
            loss = model.training_step(batch, index)
            probe.backward_start()
            loss.backward()
            probe.backward_end()
            probe.opt_start()
            optimizer.step()
            probe.opt_end()
            if probe.done:
                break
    return name


def run_pear(a, probe):
    """PEAR's own training entry point on its binary knapsack, as clean_worker.py calls it, on the CPU; the arm's
    loss replaces PEAR's unless the arm is native."""
    pear = ROOT / "pear"
    upstream = pear / "benchmarks" / "pear" / "upstream"
    sys.path[:0] = [str(upstream / "pkg"), str(upstream), str(pear)]
    import gurobipy as gp
    import torch
    import experiments.lp.run as native_run
    from benchmarks.pear.clean_config import BATCH_SIZE, Arm
    from benchmarks.pear.vsj import VSJLoss

    arm = Arm(**json.loads(a.config.read_text()))
    native_optimize, native_create = gp.Model.optimize, native_run.create_trainer

    def optimize(self, *pos, **kw):
        self.Params.Threads = 1
        return native_optimize(self, *pos, **kw)

    def create_trainer(*pos, **kw):
        kw.update(device="cpu", max_time=1e9)
        trainer = native_create(*pos, **kw)
        if arm.backward != "native":
            trainer.loss_fn = VSJLoss(trainer.loss_fn, arm)
        probe.predictor(trainer.net)
        probe.layer_module(trainer.loss_fn)
        native_loss = trainer._compute_loss

        def compute_loss(batch):
            probe.begin(len(batch[0]), batch[0])
            loss = native_loss(batch)
            probe.watch_backward(loss)
            return loss
        trainer._compute_loss = compute_loss
        trainer.optimizer.step = probe.wrap_step(trainer.optimizer.step)
        return trainer

    native_args = argparse.Namespace(
        prob="ks", method="projection", num_item=100, feat_dim=5, deg=8, noise=0.0, n_train=1000, n_val=500,
        n_test=500, epochs=1000, batch=BATCH_SIZE, lr=arm.learning_rate, epsilon=0.01, fwd_smooth=0.1, ni_eta=0.1,
        ni_reg=1e-8, ni_delta=1e-6, seed=a.seed, hidden=[], smoothing=20, n_samples=1, sigma=1.0, threshold=-0.1,
        no_data_cache=False, save_dir=str(a.out / "cell"), data_cache_dir=str(a.data or a.out / "data"),
        grid=[5, 5])
    gp.Model.optimize, native_run.create_trainer = optimize, create_trainer
    try:
        native_run.train(native_args)
    except StopProbe:
        return arm.name
    finally:
        gp.Model.optimize, native_run.create_trainer = native_optimize, native_create
    raise RuntimeError("the training run ended before the probe's last batch")


def run_rows_pipeline(a, probe, folder, network, predictor, extra=()):
    """train.py of tsp/ or matching/, unchanged, on one row's config; the network, its predictor function, the loss
    of build_loss and torch.optim.Adam are wrapped when built."""
    sys.path.insert(0, str(ROOT / folder))
    import torch
    import train
    out = a.out / "cell"
    native_net, native_predict, native_build = getattr(train, network), getattr(train, predictor), train.build_loss

    def net(*pos, **kw):
        module = native_net(*pos, **kw)
        probe.predictor(module)
        return module

    def predict(model, inputs, *pos, **kw):
        if model.training and torch.is_grad_enabled():
            probe.begin(int(inputs.shape[0]), inputs)
        return native_predict(model, inputs, *pos, **kw)

    def build_loss(*pos, **kw):
        loss = probe.layer_callable(native_build(*pos, **kw))

        def timed(*args, **kwargs):
            value = loss(*args, **kwargs)
            probe.watch_backward(value)
            return value
        return timed

    class Adam(torch.optim.Adam):
        def step(self, *pos, **kw):
            probe.opt_start()
            result = super().step(*pos, **kw)
            probe.opt_end()
            if probe.done:
                raise StopProbe
            return result

    setattr(train, network, net)
    setattr(train, predictor, predict)
    train.build_loss, torch.optim.Adam = build_loss, Adam
    sys.argv = ["train.py", "--config", str(a.config), "--seed", str(a.seed), "--data", str(a.data),
                "--out", str(out), *extra]
    try:
        train.main()
    except StopProbe:
        return json.dumps(json.loads(a.config.read_text()), sort_keys=True)
    raise RuntimeError("the training run ended before the probe's last batch")


def run_tsp(a, probe):
    """tsp/train.py with one solver thread per batch (--workers 1)."""
    return run_rows_pipeline(a, probe, "tsp", "ConvNet", "predicted_distances", ("--workers", "1"))


def run_matching(a, probe):
    """matching/train.py, written to the interface of tsp/train.py."""
    return run_rows_pipeline(a, probe, "matching", "PureConvNet", "predicted_costs")


RUNNERS = {"knapsack": (run_knapsack, "predictor"), "pear": (run_pear, "predictor"), "tsp": (run_tsp, "layer"),
           "matching": (run_matching, "layer")}


def write_csv(path, fields, rows):
    def cell(value):
        return "%.6g" % value if isinstance(value, float) else value
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: cell(r[k]) for k in fields} for r in rows)


def summarize(a, probe, model, started):
    timed = [r for r in probe.rows if r["timed"]]
    loads = [r["load1"] for r in timed]
    crcs = "".join(r["input_crc32"] for r in probe.rows)
    out = dict(cell=a.cell, arm=a.arm, pipeline=a.pipeline, model=model, seed=a.seed, batches=len(timed),
               warmup=a.warmup, batch_size=statistics.mean(r["batch_size"] for r in timed),
               diffcp_jobs=getattr(a, "applied_diffcp_jobs", ""))
    out.update({k: statistics.mean(r[k] for r in timed) for k in PHASES + ("rss_start_gb",)})
    out.update(peak_rss_gb=max(r["peak_rss_gb"] for r in timed), load1_mean=statistics.mean(loads),
               load1_min=min(loads), load1_max=max(loads), nproc=os.cpu_count(),
               missing_cost_grad=sum(r["cost_grad_hooks"] != 1 for r in timed),
               inputs_crc32="%08x" % zlib.crc32(crcs.encode()) if crcs else "", host=socket.gethostname(),
               started=started, finished=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pipeline", choices=sorted(RUNNERS))
    parser.add_argument("--config", type=Path, required=True, help="the cell's configuration")
    parser.add_argument("--out", type=Path, required=True, help="this cell's directory")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--batches", type=int, default=40, help="timed batches after the warm-up")
    parser.add_argument("--data", type=Path, help="tsp, matching: the data folder; pear: the data cache "
                                                   "(default OUT/data, written on first use)")
    parser.add_argument("--diffcp-jobs", type=int, default=1, help="threads of diffcp's batch solves")
    parser.add_argument("--cell", default="", help="label copied into summary.csv")
    parser.add_argument("--arm", default="", help="label copied into summary.csv")
    a = parser.parse_args()
    if a.pipeline in ("tsp", "matching") and a.data is None:
        parser.error("%s needs --data" % a.pipeline)
    a.out, a.config = a.out.resolve(), a.config.resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    runner, cost_from = RUNNERS[a.pipeline]
    probe = Probe(a.warmup, a.batches, cost_from)
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    import torch
    torch.set_num_threads(1)
    one_thread_diffcp(a)
    model = runner(a, probe)
    if not probe.done:
        raise RuntimeError("stopped after %d of %d batches" % (len(probe.rows), probe.total))
    summary = summarize(a, probe, model, started)
    write_csv(a.out / "batches.csv", BATCH_FIELDS, probe.rows)
    write_csv(a.out / "summary.csv", SUMMARY_FIELDS, [summary])
    meta = dict(argv=sys.argv, args={k: str(v) for k, v in vars(a).items()}, python=platform.python_version(),
                torch=torch.__version__, torch_threads=torch.get_num_threads(),
                env={k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                    "CUDA_VISIBLE_DEVICES")})
    (a.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("PROBE %s %s %s seed=%d batches=%d step=%.1fms layer_fwd=%.1fms layer_bwd=%.1fms pred_fwd=%.1fms "
          "pred_bwd_opt=%.1fms other=%.1fms cpu=%.1fms peak=%.3fGB load1=%.1f inputs=%s"
          % (a.pipeline, a.cell, a.arm, a.seed, summary["batches"], summary["step_ms"], summary["layer_fwd_ms"],
             summary["layer_bwd_ms"], summary["pred_fwd_ms"], summary["pred_bwd_opt_ms"], summary["other_ms"],
             summary["step_cpu_ms"], summary["peak_rss_gb"], summary["load1_mean"], summary["inputs_crc32"]),
          file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
