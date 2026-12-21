"""Train rows of matching_rows.json, each seed into runs/<row>/seed<n>.

    python run_rows.py --data DIR --rows B V --seeds 0 1 2 -j 2 --threads 4
Without --rows every row runs, without --seeds the seeds the paper reports. Finished runs are skipped and stopped runs
continue from their last epoch."""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="folder of the matching data, e.g. 4x4_mnist_nonunique")
    parser.add_argument("--rows", nargs="*")
    parser.add_argument("--seeds", nargs="*", type=int)
    parser.add_argument("--out", default=os.path.join(HERE, "runs"))
    parser.add_argument("-j", "--jobs", type=int, default=1, help="runs at a time")
    parser.add_argument("--threads", type=int, default=1, help="CPU threads per run")
    args = parser.parse_args()
    rows = {row["row"]: row for row in json.load(open(os.path.join(HERE, "matching_rows.json")))}
    unknown = set(args.rows or []) - set(rows)
    if unknown:
        parser.error(f"unknown rows: {' '.join(sorted(unknown))}")
    threads = str(args.threads)
    env = dict(os.environ, OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads, OPENBLAS_NUM_THREADS=threads)

    def run(task):
        row, seed = task
        out = os.path.join(args.out, row["row"], f"seed{seed}")
        if os.path.exists(os.path.join(out, "metrics.csv")):
            return 0
        os.makedirs(out, exist_ok=True)
        config = os.path.join(out, "config.json")
        with open(config, "w") as stream:
            json.dump(row["config"], stream)
        with open(os.path.join(out, "run.log"), "a") as log:
            command = [sys.executable, os.path.join(HERE, "train.py"), "--config", config, "--seed", str(seed),
                       "--data", args.data, "--out", out]
            code = subprocess.call(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        print(f"{row['row']} seed {seed} exit {code}", flush=True)
        return code

    tasks = [(rows[name], seed) for name in (args.rows or rows)
             for seed in (range(rows[name]["seeds"]) if args.seeds is None else args.seeds)]
    with ThreadPoolExecutor(args.jobs) as pool:
        sys.exit(1 if any(list(pool.map(run, tasks))) else 0)


if __name__ == "__main__":
    main()
