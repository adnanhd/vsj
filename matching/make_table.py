"""Test regret of the trained rows, mean +- sample std over the finished seeds, next to the paper's value."""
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
    print(f"{'table':<6}{'row':<5}{'seeds':<7}{'reproduced':<18}{'paper':<18}name")
    for row in json.load(open(os.path.join(HERE, "matching_rows.json"))):
        values = []
        for path in glob.glob(os.path.join(args.out, row["row"], "seed*", "metrics.csv")):
            values += [float(r["regret"]) for r in csv.DictReader(open(path)) if r["split"] == "test"]
        if values:
            spread = f"+-{statistics.stdev(values):.4f}" if len(values) > 1 else ""
            print(f"{row['table']:<6}{row['row']:<5}{len(values)}/{row['seeds']:<5}"
                  f"{f'{statistics.mean(values):.4f}{spread}':<18}{row['test_regret'] or '-':<18}{row['name']}")


if __name__ == "__main__":
    main()
