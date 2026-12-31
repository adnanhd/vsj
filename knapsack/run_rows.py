"""Run the fractional-knapsack rows of the paper's tables.

Each entry of knapsack_rows.json is one table row: the table it belongs to
("vsj" = explicit-Jacobian table, "vjp" = loss-dependent table), its row id, the
reported test regret (mean +- sample std over seeds 0-4), and the exact
configuration that produced it. This script writes that configuration into its
own run directory and trains it with Knapsack/testknapsack.py.

    python run_rows.py                     # every row, 5 seeds each
    python run_rows.py --rows B1 R1 I1     # a subset
    python run_rows.py --table vsj -j 8    # one table, 8 rows in parallel
"""
import argparse, json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--rows", nargs="*")
ap.add_argument("--table", choices=("vsj", "vjp"))
ap.add_argument("--out", default=os.path.join(HERE, "runs"))
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("-j", "--jobs", type=int, default=1)
args = ap.parse_args()

rows = json.load(open(os.path.join(HERE, "knapsack_rows.json")))
rows = [r for r in rows if (not args.table or r["table"] == args.table)
        and (not args.rows or r["row"] in args.rows)]
env = dict(os.environ, PYTHONPATH=os.pathsep.join((HERE, os.path.dirname(HERE))) + os.pathsep + os.environ.get("PYTHONPATH", ""),
           PREDOPT_NSEED=str(args.seeds), CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")


def run(r):
    d = os.path.join(args.out, r["table"], r["row"])
    for sub in ("Rslt", "LearningCurve", "ckpt_dir"):
        os.makedirs(os.path.join(d, sub), exist_ok=True)
    json.dump(r["config"], open(os.path.join(d, "config.json"), "w"))
    with open(os.path.join(d, "run.log"), "w") as log:
        rc = subprocess.call([sys.executable, os.path.join(HERE, "Knapsack", "testknapsack.py"),
                              "--runs-root", d], cwd=d, env=env, stdout=log, stderr=subprocess.STDOUT)
    print("%-4s %-6s exit=%d" % (r["table"], r["row"], rc), flush=True)
    return rc


with ThreadPoolExecutor(args.jobs) as pool:
    codes = list(pool.map(run, rows))
sys.exit(1 if any(codes) else 0)
