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
    for name in sorted({name for row in rows for name in row["models"].split(",")}):
        print(f"{args.problem}/{name}.pt")


if __name__ == "__main__":
    main()
