"""Table 17: collapsed and stalled runs of the SPO+ and Blackbox rows of Table 4 over seeds 0-19, and their test regret,
mean +- sample std over the finished seeds, next to the paper's values.

A run is collapsed when no test instance is decoded to its optimal tour, stalled when more than none and fewer than 50%
are, and regular when at least 95% are (App. H.9). A run between 50% and 95% is reported on stderr. Reads the
metrics.csv that train.py writes in OUT/<row>/seed<n>; --runs prints each run instead.
"""
import argparse
import csv
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# row of tsp_rows.json, method, collapsed and stalled runs printed in Table 17
PAPER = (("22", "Native Blackbox", 4, 0), ("27", "Blackbox + VSJ", 0, 1), ("1", "Native SPO+", 0, 11),
         ("4", "SPO+ + VSJ", 0, 5))


def outcome(optimal):
    """The outcome of a run from its share of test instances decoded to the optimal tour."""
    if optimal == 0.0:
        return "collapsed"
    if optimal < 0.5:
        return "stalled"
    return "regular" if optimal >= 0.95 else "between"


def test_metrics(path):
    """Test regret and share of optimal test tours of one run."""
    test = next(r for r in csv.DictReader(open(path)) if r["split"] == "test")
    if "optimal" not in test:
        sys.exit(f"{path} has no column optimal: delete it and rerun run_rows.py, which evaluates the last checkpoint "
                 f"without training")
    return float(test["regret"]), float(test["optimal"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=os.path.join(HERE, "runs"))
    parser.add_argument("--runs", action="store_true",
                        help="print row, seed, share of optimal test tours, test regret and outcome of each run")
    args = parser.parse_args()
    rows = {row["row"]: row for row in json.load(open(os.path.join(HERE, "tsp_rows.json")))}
    if not args.runs:
        print(f"{'row':<5}{'seeds':<7}{'collapsed':<11}{'paper':<11}{'stalled':<11}{'paper':<11}{'regret':<18}"
              f"{'paper':<18}method")
    for name, method, collapsed, stalled in PAPER:
        seeds = rows[name]["seeds"]
        runs = {}
        for seed in range(seeds):
            path = os.path.join(args.out, name, f"seed{seed}", "metrics.csv")
            if os.path.exists(path):
                runs[seed] = test_metrics(path)
        for seed, (regret, optimal) in runs.items():
            if args.runs:
                print(f"{name}\t{seed}\t{optimal!r}\t{regret!r}\t{outcome(optimal)}")
            elif outcome(optimal) == "between":
                print(f"row {name} seed {seed}: {optimal:.3f} of the test tours optimal, neither stalled nor regular",
                      file=sys.stderr)
        if args.runs or not runs:
            continue
        outcomes = [outcome(optimal) for _, optimal in runs.values()]
        counts = {kind: f"{outcomes.count(kind)}/{len(runs)}" for kind in ("collapsed", "stalled")}
        regrets = [regret for regret, _ in runs.values()]
        spread = f"+-{statistics.stdev(regrets):.4f}" if len(regrets) > 1 else ""
        print(f"{name:<5}{len(runs)}/{seeds:<5}{counts['collapsed']:<11}{f'{collapsed}/{seeds}':<11}"
              f"{counts['stalled']:<11}{f'{stalled}/{seeds}':<11}{f'{statistics.mean(regrets):.4f}{spread}':<18}"
              f"{rows[name]['test_regret']:<18}{method}")


if __name__ == "__main__":
    main()
