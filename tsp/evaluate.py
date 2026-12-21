"""Regret of trained predictors: the exact tour on the predicted distances, against the optimal tour; then the share of
instances whose decoded tour is the optimal tour.

    python evaluate.py --data DIR [--split test] MODEL.pt [MODEL.pt ...]
MODEL.pt is the model.pt of a training run or a file of models/."""
import argparse

import torch

from train import TRAINING, ConvNet, evaluate, load_flags, load_split


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--data", required=True, help="folder 40_countries_from_100 of the Globe TSP data")
    parser.add_argument("--split", choices=("test", "val"), default="test")
    args = parser.parse_args()
    data = load_split(args.data, args.split, load_flags(args.data))
    for path in args.models:
        state = torch.load(path, map_location="cpu", weights_only=True)
        model = ConvNet()
        model.load_state_dict({name: value for name, value in state.items() if not name.startswith("q.")})
        regret, optimal = evaluate(model, data, TRAINING["batch"], TRAINING["decode_seconds"])
        print(f"{path}\t{regret:.6f}\t{optimal:.3f}", flush=True)


if __name__ == "__main__":
    main()
