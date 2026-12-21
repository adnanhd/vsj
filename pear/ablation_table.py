"""Regret (%) of the arms of run_ablation.sh, mean +- sample std over the finished seeds, next to the paper's test regret."""
import argparse
import csv
import glob
import os
import re
import statistics

PAPER = {
    "adaptive": "0.3834+-0.0284", "shuffled": "2.4204+-0.2947", "zero": "3.1431+-0.8913", "dxpp": "0.4587+-0.0346",
    "adaptive_mu0.001": "0.4558+-0.2459", "adaptive_mu0.1": "0.4502+-0.0406", "adaptive_mu1": "0.5521+-0.0561",
    "adaptive_mu10": "0.6746+-0.0707",
}


def summary(values):
    if not values:
        return "-"
    return f"{statistics.mean(values):.4f}" + (f"+-{statistics.stdev(values):.4f}" if len(values) > 1 else "")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "ablation"))
    args = parser.parse_args()
    runs = {}
    for path in sorted(glob.glob(os.path.join(args.out, "*_seed*", "result.csv"))):
        arm = re.sub(r"_seed\d+$", "", os.path.basename(os.path.dirname(path)))
        runs.setdefault(arm, []).append(next(csv.DictReader(open(path))))
    print(f"{'arm':<26}{'seeds':<7}{'validation':<18}{'test':<18}paper (test)")
    for arm in [a for a in PAPER if a in runs] + [a for a in runs if a not in PAPER]:
        rows = runs[arm]
        validation = summary([float(r["best_validation_regret_percent"]) for r in rows])
        test = summary([float(r["test_regret_percent"]) for r in rows if r.get("test_regret_percent")])
        print(f"{arm:<26}{len(rows):<7}{validation:<18}{test:<18}{PAPER.get(arm, '-')}")
    grid = {arm: statistics.mean(float(r["best_validation_regret_percent"]) for r in rows if int(r["seed"]) < 5)
            for arm, rows in runs.items() if re.fullmatch(r"dxpp_lr.+_d.+_z.+", arm)
            and {int(r["seed"]) for r in rows} >= set(range(5))}
    if grid:  # the dXPP setting with the lowest mean validation regret over seeds 0-4
        best = min(grid, key=grid.get)
        print(f"selected dXPP setting: {best} (mean validation regret {grid[best]:.4f} over seeds 0-4)")


if __name__ == "__main__":
    main()
