"""Regret of the trained rows, mean +- sample std over the finished seeds, next to the paper's value: the test regret and,
for the rows of Tabs. 23-25, the validation regret."""
import argparse
import csv
import glob
import json
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=os.path.join(HERE, "runs"))
    args = parser.parse_args()
    print(f"{'table':<12}{'row':<24}{'seeds':<7}{'split':<6}{'reproduced':<18}{'paper':<18}name")
    for row in json.load(open(os.path.join(HERE, "matching_rows.json"))):
        runs = [list(csv.DictReader(open(path)))
                for path in glob.glob(os.path.join(args.out, row["row"], "seed*", "metrics.csv"))]
        for split, paper in ("test", row.get("test_regret")), ("val", row.get("validation_regret")):
            if not runs or (paper is None and split == "val"):
                continue
            values = [float(r["regret"]) for run in runs for r in run if r["split"] == split]
            spread = f"+-{statistics.stdev(values):.4f}" if len(values) > 1 else ""
            print(f"{row['table']:<12}{row['row']:<24}{len(values)}/{row['seeds']:<5}{split:<6}"
                  f"{f'{statistics.mean(values):.4f}{spread}':<18}{paper or '-':<18}{row['name']}")


if __name__ == "__main__":
    main()
