"""Run the cells of Table 21 one at a time, native and VSJ back to back, one thread per process.

    python run_cells.py --tsp-data DIR --matching-data DIR       # every cell: seeds 0-2, 5 warm-up + 40 timed batches
    python run_cells.py --cells knapsack-spo pear --seeds 0 --warmup 1 --batches 3
    python run_cells.py -n                                       # print the commands, run nothing

A cell is one arm of one row of cells.json on one seed. It runs probe.py in the Python of its benchmark
(<benchmark>/.venv/bin/python, or --python <benchmark>=PATH) and writes OUT/<cell>/<arm>/seed<s>/. The arms alternate
their order with the seed. Finished cells are skipped. Prints one line per cell (cell, arm, seed, exit code, decision
layer forward and backward and complete step in ms, peak memory in GB) and collects every summary into OUT/timing.csv.
"""
import argparse
import csv
import glob
import json
import os
import shlex
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ROWS = {"knapsack": "knapsack/knapsack_rows.json", "tsp": "tsp/tsp_rows.json",
        "matching": "matching/matching_rows.json"}
SHOWN = ("layer_fwd_ms", "layer_bwd_ms", "step_ms", "peak_rss_gb")


def resolve(pipeline, spec):
    """The configuration of one arm: a row of the benchmark's rows file with the arm's overrides, or a pear/ arm."""
    if pipeline == "pear":
        return json.load(open(os.path.join(ROOT, "pear", spec["config"])))
    path = os.path.join(ROOT, ROWS[pipeline])
    if not os.path.exists(path):
        raise FileNotFoundError(f"{ROWS[pipeline]} is not in this checkout")
    rows = [r for r in json.load(open(path)) if r["row"] == spec["row"] and spec.get("table") in (None, r.get("table"))]
    if len(rows) != 1:
        raise KeyError(f"{ROWS[pipeline]} has {len(rows)} rows {spec}")
    config = json.loads(json.dumps(rows[0]["config"]))
    (config[0] if isinstance(config, list) else config).update(spec.get("set", {}))
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cells", nargs="*", help="cell names of cells.json; default all")
    parser.add_argument("--arms", nargs="*", default=["native", "vsj"])
    parser.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--batches", type=int, default=40)
    parser.add_argument("--out", default=os.path.join(HERE, "runs"))
    parser.add_argument("--tsp-data", help="folder 40_countries_from_100 of the Globe TSP data")
    parser.add_argument("--matching-data", help="folder 4x4_mnist_nonunique of the MNIST matching data")
    parser.add_argument("--python", nargs="*", default=[], metavar="BENCHMARK=PATH",
                        help="interpreter of a benchmark, e.g. knapsack=/opt/venv/bin/python")
    parser.add_argument("-n", "--dry-run", action="store_true", help="print the commands only")
    args = parser.parse_args()
    cells = json.load(open(os.path.join(HERE, "cells.json")))
    unknown = set(args.cells or []) - {c["cell"] for c in cells}
    if unknown:
        parser.error(f"unknown cells: {' '.join(sorted(unknown))}")
    cells = [c for c in cells if not args.cells or c["cell"] in args.cells]
    pythons = {p: os.path.join(ROOT, p, ".venv", "bin", "python") for p in ("knapsack", "pear", "tsp", "matching")}
    pythons.update(dict(item.split("=", 1) for item in args.python))
    data = {"tsp": args.tsp_data, "matching": args.matching_data, "pear": os.path.join(args.out, "data", "pear")}
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", OSQP_ALGEBRA_BACKEND="builtin")

    for cell in cells:
        pipe = cell["pipeline"]
        for seed in args.seeds:
            for arm in (("native", "vsj") if seed % 2 == 0 else ("vsj", "native")):
                if arm not in args.arms:
                    continue
                out = os.path.join(args.out, cell["cell"], arm, f"seed{seed}")
                command = [pythons[pipe], os.path.join(HERE, "probe.py"), pipe, "--config",
                           os.path.join(out, "config.json"), "--out", out, "--seed", str(seed), "--warmup",
                           str(args.warmup), "--batches", str(args.batches), "--cell", cell["cell"], "--arm", arm]
                if pipe in data:
                    if data[pipe] is None:
                        print(f"{cell['cell']} {arm} seed {seed}: --{pipe}-data is required", file=sys.stderr)
                        continue
                    command += ["--data", data[pipe]]
                if args.dry_run:
                    print(shlex.join(command))
                    continue
                if os.path.exists(os.path.join(out, "summary.csv")):
                    continue
                try:
                    config = resolve(pipe, cell[arm])
                except (FileNotFoundError, KeyError) as error:
                    print(f"{cell['cell']} {arm} seed {seed}: {error}", file=sys.stderr)
                    continue
                os.makedirs(out, exist_ok=True)
                with open(os.path.join(out, "config.json"), "w") as stream:
                    json.dump(config, stream)
                with open(os.path.join(out, "probe.log"), "w") as log:
                    code = subprocess.call(command, cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT)
                shown = [""] * len(SHOWN)
                if code == 0:
                    summary = next(csv.DictReader(open(os.path.join(out, "summary.csv"))))
                    shown = [summary[k] for k in SHOWN]
                print("\t".join([cell["cell"], arm, str(seed), str(code), *shown]), flush=True)
    if args.dry_run:
        return
    order = [c["cell"] for c in json.load(open(os.path.join(HERE, "cells.json")))]
    rows = [r for c in order for path in sorted(glob.glob(os.path.join(args.out, c, "*", "seed*", "summary.csv")))
            for r in csv.DictReader(open(path))]
    if rows:
        with open(os.path.join(args.out, "timing.csv"), "w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
