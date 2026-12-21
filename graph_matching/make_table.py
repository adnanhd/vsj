"""Print the trained rows of gm_rows.json next to the paper: accuracy and F1 (%), mean +- sample std over seeds."""
import argparse
import json
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))


def summary(values):
    if not values:
        return "-"
    return f"{statistics.mean(values):.2f}+-{statistics.stdev(values):.2f}" if len(values) > 1 else f"{values[0]:.2f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", default=os.path.join(HERE, "runs"))
    args = parser.parse_args()
    print("table\trow\tseeds\taccuracy\tpaper\tf1\tpaper\tname")
    for row in json.load(open(os.path.join(HERE, "gm_rows.json"))):
        found = [os.path.join(args.runs, row["row"], f"seed{s}", "metrics.json") for s in row["seeds"]]
        metrics = [json.load(open(path)) for path in found if os.path.exists(path)]
        print("\t".join([row["table"], row["row"], f"{len(metrics)}/{len(row['seeds'])}",
                         summary([m["accuracy"] for m in metrics]), row["accuracy"],
                         summary([m["f1"] for m in metrics]), row["f1"], row["name"]]))


if __name__ == "__main__":
    main()
