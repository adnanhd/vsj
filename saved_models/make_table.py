"""Print each number of numbers.tsv beside the one its runs gave.

    python make_table.py                                            # from the regrets the runs logged, recorded.tsv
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


def read_recorded():
    """The same from recorded.tsv, by split and name of the model."""
    scores = {"test": {}, "val": {}}
    with open(os.path.join(HERE, "recorded.tsv")) as file:
        for row in csv.DictReader(file, delimiter="\t"):
            scores[row["split"]][row["model"]] = [float(row["regret"]), float(row["optimal"])]
    return scores


def number(kind, scores):
    """The printed form of a number: mean and sample standard deviation of the regret, or a count of runs (Table 17)."""
    if kind == "collapsed":
        return f"{sum(optimal == 0.0 for _, optimal in scores)}/{len(scores)}"
    if kind == "stalled":
        return f"{sum(0.0 < optimal < 0.5 for _, optimal in scores)}/{len(scores)}"
    regrets = [score[0] for score in scores]
    if kind == "mean of rounded":
        regrets = [round(regret, 4) for regret in regrets]
    deviation = statistics.stdev(regrets) if len(regrets) > 1 else 0
    return f"{statistics.mean(regrets):.4f}+-{deviation:.4f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test", nargs="+", default=[], metavar="SCORES")
    parser.add_argument("--val", nargs="+", default=[], metavar="SCORES")
    args = parser.parse_args()
    if args.test or args.val:
        scores = {"test": read_scores(args.test), "val": read_scores(args.val)}
    else:
        scores = read_recorded()
    print("table\tcolumn\trow\tprinted\truns\tequal")
    with open(os.path.join(HERE, "numbers.tsv")) as file:
        for row in csv.DictReader(file, delimiter="\t", quoting=csv.QUOTE_NONE):
            groups = [group.split(",") for group in row["models"].split(";")]
            known = scores[row["split"]]
            if all(name in known for group in groups for name in group):
                if row["kind"] == "difference":  # of the two printed means
                    ours, native = (round(statistics.mean(round(known[name][0], 4) for name in group), 4) for group in groups)
                    value = f"{ours - native:.4f}"
                else:
                    value = number(row["kind"], [known[name] for name in groups[0]])
                equal = "yes" if value == row["printed"] else "no"
                print(row["table"], row["column"], row["row"], row["printed"], value, equal, sep="\t")


if __name__ == "__main__":
    main()
