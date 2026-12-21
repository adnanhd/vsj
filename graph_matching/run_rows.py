"""Train rows of gm_rows.json, each seed into runs/<row>/seed<n>.

    python run_rows.py --data DIR --rows H S V --seeds 123 124 125 -j 3 --gpus 0 1 2
Without --rows every row runs, without --seeds the seeds the paper reports. Runs that wrote metrics.json are skipped;
run i of those started goes to GPU gpus[i % len(gpus)]. -n prints the runs that would start."""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import count

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="folder with annotations/, VOC2011/ and voc2011_pairs.npz")
    parser.add_argument("--rows", nargs="*")
    parser.add_argument("--seeds", nargs="*", type=int)
    parser.add_argument("--out", default=os.path.join(HERE, "runs"))
    parser.add_argument("-j", "--jobs", type=int, default=1, help="runs at a time")
    parser.add_argument("--gpus", nargs="*", default=[], help="CUDA device ids the runs are spread over")
    parser.add_argument("-n", "--dry-run", action="store_true", help="print the runs that would start, start none")
    args = parser.parse_args()
    rows = {row["row"]: row for row in json.load(open(os.path.join(HERE, "gm_rows.json")))}
    unknown = set(args.rows or []) - set(rows)
    if unknown:
        parser.error(f"unknown rows: {' '.join(sorted(unknown))}")
    started = count()

    def run(task):
        row, seed = task
        out = os.path.join(args.out, row["row"], f"seed{seed}")
        if os.path.exists(os.path.join(out, "metrics.json")):
            return 0
        os.makedirs(out, exist_ok=True)
        config = os.path.join(out, "config.json")
        json.dump(row["config"], open(config, "w"))
        env = dict(os.environ)
        if args.gpus:
            env["CUDA_VISIBLE_DEVICES"] = args.gpus[next(started) % len(args.gpus)]
        with open(os.path.join(out, "run.log"), "w") as log:
            code = subprocess.call([sys.executable, os.path.join(HERE, "train.py"), "--config", config,
                                    "--seed", str(seed), "--data", args.data, "--out", out],
                                   env=env, stdout=log, stderr=subprocess.STDOUT)
        print(f"{row['row']} seed {seed} exit {code}", flush=True)
        return code

    tasks = [(rows[name], seed) for name in (args.rows or rows) for seed in (args.seeds or rows[name]["seeds"])]
    if args.dry_run:
        for row, seed in tasks:
            out = os.path.join(args.out, row["row"], f"seed{seed}")
            if not os.path.exists(os.path.join(out, "metrics.json")):
                print(f"{row['row']}\t{seed}\t{out}")
        return
    with ThreadPoolExecutor(args.jobs) as pool:
        sys.exit(1 if any(list(pool.map(run, tasks))) else 0)


if __name__ == "__main__":
    main()
