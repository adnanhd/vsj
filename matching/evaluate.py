"""Regret of trained predictors: the exact matching on the predicted costs, against the optimal matching.

    python evaluate.py --data DIR [--split test] MODEL.pt [MODEL.pt ...]
MODEL.pt is the model.pt of a training run; the network's width is read from it."""
import argparse

import torch

from train import TRAINING, PureConvNet, cell_statistics, evaluate, load_split


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--data", required=True, help="folder of the matching data, e.g. 4x4_mnist_nonunique")
    parser.add_argument("--split", choices=("test", "val"), default="test")
    args = parser.parse_args()
    images, digits, _ = load_split(args.data, "train")
    statistics = cell_statistics(images, digits.shape[1])
    data = load_split(args.data, args.split)
    for path in args.models:
        state = torch.load(path, map_location="cpu", weights_only=True)
        model = PureConvNet(state["conv1.weight"].shape[0])
        model.load_state_dict({key: value for key, value in state.items() if not key.startswith("q.")})  # without Q
        print(f"{path}\t{evaluate(model, data, statistics, TRAINING['batch']):.6f}", flush=True)


if __name__ == "__main__":
    main()
