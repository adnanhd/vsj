"""List the model files that a problem needs on a split, one per line.

    python list_models.py tsp test"""
import argparse
import csv
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("problem", choices=("tsp", "matching"))
    parser.add_argument("split", choices=("test", "val"))
    args = parser.parse_args()
    with open(os.path.join(HERE, "numbers.tsv")) as file:
        rows = [row for row in csv.DictReader(file, delimiter="\t", quoting=csv.QUOTE_NONE)
                if (row["problem"], row["split"]) == (args.problem, args.split)]
    names = {name for row in rows for group in row["models"].split(";") for name in group.split(",")}
    for name in sorted(name for name in names if "/" not in name):  # a run whose model is not in the archive has a folder name
        print(f"{args.problem}/{name}.pt")


if __name__ == "__main__":
    main()
