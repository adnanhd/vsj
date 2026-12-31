"""Run the synthetic Portfolio cells of the paper's tables (degree 16, noise 2, seeds 0-4 each).

Each entry of portfolio_rows.json is one cell: its run folder name and the exact configuration that produced it. This
script writes that configuration into the cell's own run folder and trains it with Portfolio/test_sp.py.

    python run_rows.py                          # every cell, 5 seeds each
    python run_rows.py --cells 'predopt/*/OptNet/*' -j 8
"""
import argparse, fnmatch, json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--cells", nargs="*", help="glob patterns over the cell names")
ap.add_argument("--out", default=os.path.join(HERE, "runs"))
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("-j", "--jobs", type=int, default=1)
args = ap.parse_args()

rows = [r for r in json.load(open(os.path.join(HERE, "portfolio_rows.json")))
        if not args.cells or any(fnmatch.fnmatch(r["cell"], p) for p in args.cells)]
env = dict(os.environ, PYTHONPATH=os.pathsep.join((HERE, os.path.dirname(HERE))) + os.pathsep + os.environ.get("PYTHONPATH", ""),
           PREDOPT_NSEED=str(args.seeds), CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")


def run(r):
    d = os.path.join(args.out, r["cell"])
    for sub in ("Rslt", "LearningCurve", "ckpt_dir"):
        os.makedirs(os.path.join(d, sub), exist_ok=True)
    json.dump(r["config"], open(os.path.join(d, "config.json"), "w"))
    with open(os.path.join(d, "run.log"), "w") as log:
        rc = subprocess.call([sys.executable, os.path.join(HERE, "Portfolio", "test_sp.py"), "--data-root", HERE,
                              "--runs-root", d], cwd=d, env=env, stdout=log, stderr=subprocess.STDOUT)
    print("%s exit=%d" % (r["cell"], rc), flush=True)
    return rc


with ThreadPoolExecutor(args.jobs) as pool:
    codes = list(pool.map(run, rows))
sys.exit(1 if any(codes) else 0)
