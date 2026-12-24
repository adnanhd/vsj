"""Train one MNIST matching configuration and write its validation and test regret.

usage: python train.py --config CONFIG.json --seed 0 --data DIR --out RUN_DIR
CONFIG.json holds the config of a matching_rows.json entry. A stopped run continues from RUN_DIR/checkpoint.pt."""
import argparse
import csv
import json
import os
import random

import numpy as np
import torch
import torch.nn.functional as F

from grid_matching import edge_costs, perfect_matchings
from rules import (Blackbox, LearnedForward, LearnedQ, Project, SPOPlus, explicit_rule, independent_rows, learns_q,
                   projection)

TRAINING = dict(epochs=30, batch=70, lr=1e-3, milestones=(10, 20), channels=20, blackbox_lambda=10.0, train_size=None)
CELL = 22  # pixels per side of a cell


class PureConvNet(torch.nn.Module):
    """A 22x22 cell to its vertex cost: two 5x5 convolutions, a global max pool and a 1x1 convolution."""

    def __init__(self, channels):
        super().__init__()
        self.conv1 = torch.nn.Conv2d(1, channels, 5)
        self.conv2 = torch.nn.Conv2d(channels, channels, 5)
        self.conv3 = torch.nn.Conv2d(channels, 1, 1)

    def forward(self, cells):
        x = F.relu(self.conv2(F.relu(self.conv1(cells))))
        return self.conv3(F.adaptive_max_pool2d(x, (1, 1)))


def load_split(folder, split):
    """Board images [N, 1, 22k, 22k] (mapped), digits [N, k, k] and optimal matchings [N, E] of one split."""
    read = lambda name, **kw: np.load(os.path.join(folder, f"{split}_{name}.npy"), **kw)
    return (read("full_images", mmap_mode="r"), read("board").astype(np.float32),
            read("perfect_matching").astype(np.float32))


def cells(images, rows, k):
    """The k*k cells of the boards rows, [len, k*k, 22, 22], in the dtype of the file."""
    x = np.asarray(images[rows])
    x = x.reshape(len(x), k, CELL, k, CELL)
    return x.transpose(0, 1, 3, 2, 4).reshape(len(x), k * k, CELL, CELL)


def cell_statistics(images, k, chunk=64):
    """Mean and std of each cell position over the boards, summed board by board in float64."""

    def total(f):
        acc = np.zeros(k * k)
        for at in range(0, len(images), chunk):
            x = f(cells(images, slice(at, at + chunk), k))
            for part in np.add.reduce(x.reshape(len(x), k * k, CELL * CELL), axis=2):
                acc += part
        return acc.reshape(1, k * k, 1, 1)

    count = len(images) * CELL * CELL
    mean = total(lambda x: x) / count
    return mean, np.sqrt(total(lambda x: np.square(x - mean)) / count)


def normalized(images, rows, k, statistics):
    """The cells of the boards rows minus the cell mean, over the cell std, in float32."""
    x = cells(images, rows, k)
    x -= statistics[0]
    x /= statistics[1]
    return torch.from_numpy(x.astype(np.float32))


def predicted_costs(model, cells_):
    """Edge costs [B, E] from the vertex costs the network gives each cell."""
    b, n = cells_.shape[:2]
    k = int(round(n ** 0.5))
    return edge_costs(model(cells_.reshape(b * n, 1, CELL, CELL)).reshape(b, k, k).abs())


def hamming(found, true):
    return (found * (1.0 - true) + (1.0 - found) * true).mean(0).sum()


def build_loss(config, k, settings, model):
    """loss(predicted edge costs, digits, optimal matchings) of one configuration; model.q is the learned Q, if any."""
    if "native" in config or "vsj" in config:
        rule = explicit_rule(k, config)
        return lambda costs, digits, matchings: hamming(rule(costs, model.q() if learns_q(config) else None), matchings)
    correction, learned, solve = projection(k, config), None, lambda costs: perfect_matchings(costs, k)
    if config.get("forward") == "Q":
        learned = solve = LearnedForward(independent_rows(k))

    def loss(costs, digits, matchings):
        decision, Q = {}, None
        if learned:
            Q = model.q()
            learned.set_q(Q)
        corrected = costs if correction is None else Project.apply(costs, Q, correction, decision)
        if config["update"] == "spo":
            if correction:
                decision["y"] = torch.as_tensor(solve(costs.detach().numpy()), dtype=costs.dtype)
            return SPOPlus.apply(corrected, edge_costs(digits), matchings, solve).mean()
        precise = corrected.double() if learned else corrected
        found = Blackbox.apply(precise, settings["blackbox_lambda"], solve).to(costs.dtype)
        decision["y"] = found.detach()
        return hamming(found, matchings)

    return loss


def evaluate(model, data, statistics, batch):
    """Mean over the boards with nonzero optimal cost of (cost of the matching on the predicted costs / optimal
    cost - 1), costs read off the digits."""
    images, digits, matchings = data
    k = digits.shape[1]
    model.eval()
    regret = []
    with torch.no_grad():
        for at in range(0, len(digits), batch):
            part = slice(at, at + batch)
            found = perfect_matchings(predicted_costs(model, normalized(images, part, k, statistics)).numpy(), k)
            true = edge_costs(torch.from_numpy(digits[part])).double().numpy()
            optimal = (matchings[part] * true).sum(1)
            regret.append(((found * true).sum(1) / np.where(optimal > 0, optimal, 1.0) - 1.0)[optimal > 0])
    return float(np.concatenate(regret).mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--data", required=True, help="folder of the matching data, e.g. 4x4_mnist_nonunique")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    config = json.load(open(args.config))
    settings = {**TRAINING, **config.get("training", {})}
    os.makedirs(args.out, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    images, digits, matchings = load_split(args.data, "train")
    k = digits.shape[1]
    statistics = cell_statistics(images, k)
    model = PureConvNet(settings["channels"])
    if learns_q(config):
        model.q = LearnedQ(matchings.shape[1])  # OptNet's Q, trained with the network
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["lr"])
    schedule = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=list(settings["milestones"]), gamma=0.1)
    loss_of = build_loss(config, k, settings, model)
    order, first = np.arange(settings["train_size"] or len(digits)), 1

    saved = os.path.join(args.out, "checkpoint.pt")
    if os.path.exists(saved):
        state = torch.load(saved, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        np.random.set_state(state["numpy"])
        order, first = state["order"], state["epoch"] + 1

    for epoch in range(first, settings["epochs"] + 1):
        model.train()
        np.random.shuffle(order)
        total = 0.0
        for at in range(0, len(order), settings["batch"]):
            part = order[at:at + settings["batch"]]
            costs = predicted_costs(model, normalized(images, part, k, statistics))
            loss = loss_of(costs, torch.from_numpy(digits[part]), torch.from_numpy(matchings[part]))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(part)
        schedule.step()
        print(f"epoch {epoch} loss {total / len(order):.6f}", flush=True)
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), schedule=schedule.state_dict(),
                        numpy=np.random.get_state(), order=order, epoch=epoch), saved + ".part")
        os.replace(saved + ".part", saved)

    torch.save(model.state_dict(), os.path.join(args.out, "model.pt"))
    with open(os.path.join(args.out, "metrics.csv"), "w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("split", "regret"))
        for split in ("val", "test"):
            regret = evaluate(model, load_split(args.data, split), statistics, settings["batch"])
            writer.writerow((split, repr(regret)))
            print(f"{split} regret {regret:.4f}", flush=True)


if __name__ == "__main__":
    main()
