"""Print each number of numbers.tsv beside the one its models give.

    python make_table.py --test SCORES [SCORES ...] --val SCORES [SCORES ...]
SCORES is the output of tsp/evaluate.py or matching/evaluate.py. A number whose models are not all scored is left out."""
import argparse
import csv
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))


def read_scores(paths):
    """Regret and share of optimal decisions of each model, by the name of its file."""
    scores = {}
    for path in paths:
        with open(path) as file:
            for line in file:
                model, *values = line.rstrip("\n").split("\t")
                scores[os.path.basename(model).removesuffix(".pt")] = [float(value) for value in values]
    return scores


def number(kind, scores):
    """The printed form of a number: mean and sample standard deviation of the regret, or a count of runs (Table 17)."""
    if kind == "collapsed":
        return str(sum(optimal == 0.0 for _, optimal in scores))
    if kind == "stalled":
        return str(sum(0.0 < optimal < 0.5 for _, optimal in scores))
    regrets = [score[0] for score in scores]
    deviation = statistics.stdev(regrets) if len(regrets) > 1 else 0
    return f"{statistics.mean(regrets):.4f}+-{deviation:.4f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test", nargs="+", default=[], metavar="SCORES")
    parser.add_argument("--val", nargs="+", default=[], metavar="SCORES")
    args = parser.parse_args()
    scores = {"test": read_scores(args.test), "val": read_scores(args.val)}
    print("table\tcolumn\trow\tprinted\tmodels\tequal")
    with open(os.path.join(HERE, "numbers.tsv")) as file:
        for row in csv.DictReader(file, delimiter="\t", quoting=csv.QUOTE_NONE):
            names = row["models"].split(",")
            if all(name in scores[row["split"]] for name in names):
                value = number(row["kind"], [scores[row["split"]][name] for name in names])
                equal = "yes" if value == row["printed"] else "no"
                print(row["table"], row["column"], row["row"], row["printed"], value, equal, sep="\t")


if __name__ == "__main__":
    main()
