"""Train one TSP configuration and write its test and validation regret and share of optimal tours.

usage: python train.py --config CONFIG.json --seed 0 --data DIR --out RUN_DIR [--workers 16] [--keep-epochs 1 50 100]
CONFIG.json holds the config of a tsp_rows.json entry. A stopped run continues from RUN_DIR/checkpoint.pt."""
import argparse
import csv
import json
import os
import random

import numpy as np
import torch
import torch.nn.functional as F

from gurobi_tsp import exact_tours
from rules import (Blackbox, LearnedQ, ProjectMatrix, SPOPlus, explicit_rule, learned_solver, learns_q, projection,
                   to_edges, to_matrix)

TRAINING = dict(epochs=100, batch=50, lr=5e-5, betas=(0.5, 0.999), eps=1e-3, milestones=(80, 90), blackbox_lambda=20.0,
                repellent=20.0, repellent_epochs=(15, 30), decode_seconds=60.0)


class ConvNet(torch.nn.Module):
    """A 20x40 flag to a point of R^3: two 4x4 convolutions of stride 2 and two linear layers."""

    def __init__(self):
        super().__init__()
        self.conv1 = torch.nn.Conv2d(3, 20, 4, stride=2)
        self.conv2 = torch.nn.Conv2d(20, 50, 4, stride=2)
        self.fc1 = torch.nn.Linear(50 * 4 * 4, 500)
        self.fc2 = torch.nn.Linear(500, 3)
        self.q = None

    def forward(self, flags):
        x = F.max_pool2d(F.relu(self.conv1(flags)), 2)
        x = F.adaptive_avg_pool2d(F.relu(self.conv2(x)), 4)
        return self.fc2(F.relu(self.fc1(x.flatten(1))))


def load_split(folder, split, flags):
    """The flags, distance matrices and optimal tours of one split of the Globe TSP data."""
    read = lambda name: np.load(os.path.join(folder, f"{split}_{name}.npy"))
    return read("indices"), read("distance_matrices").astype(np.float32), read("tsp_tours").astype(np.float32), flags


def load_flags(folder):
    """The country flags, normalized per channel, C-contiguous as [N, 3, 20, 40] so the convolutions see the
    memory layout the paper's runs had."""
    flags = np.array([row[2] for row in np.load(os.path.join(folder, "countries.npy"), allow_pickle=True)])
    flags = flags.transpose(0, 3, 1, 2).astype(np.float32)
    axes = dict(axis=(0, 2, 3), keepdims=True)
    return np.ascontiguousarray((flags - flags.mean(**axes)) / (flags.std(**axes) + 1e-5))


def predicted_distances(model, flags):
    """Great-circle distances between the predicted locations, and the locations."""
    b, k = flags.shape[:2]
    points = model(flags.reshape(b * k, *flags.shape[2:]))
    points = (points / points.square().sum(1, keepdim=True).sqrt()).reshape(b, k, 3)
    half_chord = torch.cdist(points, points) / 2.0
    return 2.0 * torch.asin(half_chord.clamp(-1.0 + 1e-7, 1.0 - 1e-7)), points


def hamming(found, true):
    return (found * (1.0 - true) + (1.0 - found) * true).mean(0).sum()


def build_loss(config, k, settings, workers, device):
    """loss(model, predicted distances, true distances, true tours) of one configuration."""
    if "vjp" not in config:
        rule = explicit_rule(k, config, workers, device)
        return lambda model, predicted, true, tours: hamming(
            to_matrix(rule(to_edges(predicted), None if model.q is None else model.q()), k), tours)
    correction, learned, solve = projection(k, config), None, exact_tours
    if config.get("forward") == "Q":
        learned, solve = learned_solver(k, workers)

    def loss(model, predicted, true, tours):
        decision, Q = {}, None
        if learned:
            Q = model.q()
            learned.set_q(Q)
        costs = predicted if correction is None else ProjectMatrix.apply(predicted, Q, correction, decision)
        if config["vjp"] == "spo":
            if correction:
                decision["y"] = to_edges(torch.as_tensor(solve(predicted.detach().numpy()), dtype=predicted.dtype))
            return SPOPlus.apply(costs, true, tours, solve).mean()
        precise = costs.double() if learned else costs
        found = Blackbox.apply(precise, settings["blackbox_lambda"], solve).to(costs.dtype)
        decision["y"] = to_edges(found.detach())
        return hamming(found, tours)

    return loss


def evaluate(model, data, batch, seconds, device="cpu"):
    """Mean of (length of the decoded tour / length of the optimal tour - 1) over a split, and the share of instances
    whose decoded tour is the optimal tour."""
    indices, distances, tours, flags = data
    model.eval()
    regret, optimal = [], []
    with torch.no_grad():
        for at in range(0, len(indices), batch):
            part = slice(at, at + batch)
            predicted, _ = predicted_distances(model, torch.from_numpy(flags[indices[part]]).to(device))
            found = exact_tours(predicted.cpu().numpy(), seconds)
            length = lambda tour: (tour * distances[part]).sum((1, 2), dtype=np.float64)
            regret.append(length(found) / length(tours[part]) - 1.0)
            optimal.append(np.abs(found - tours[part]).sum((1, 2)) < 0.5)
    return float(np.concatenate(regret).mean()), float(np.concatenate(optimal).mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--data", required=True, help="folder 40_countries_from_100 of the Globe TSP data")
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=1, help="threads that solve the samples of a batch")
    parser.add_argument("--keep-epochs", type=int, nargs="*", default=[], help="also save the model after these epochs")
    parser.add_argument("--device", default="cpu", help="cpu, or cuda for the OptNet row B3")
    args = parser.parse_args()
    config = json.load(open(args.config))
    settings = {**TRAINING, **config.get("training", {})}
    os.makedirs(args.out, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    flags = load_flags(args.data)
    indices, distances, tours, _ = load_split(args.data, "train", flags)
    k = indices.shape[1]
    model = ConvNet()
    if learns_q(config):
        model.q = LearnedQ(k * (k - 1) // 2)
    model.to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["lr"], betas=tuple(settings["betas"]), eps=settings["eps"])
    schedule = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=list(settings["milestones"]), gamma=0.1)
    loss_of = build_loss(config, k, settings, args.workers, args.device)
    order, first = np.arange(len(indices)), 1
    apart = ~torch.eye(k, dtype=torch.bool, device=args.device)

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
            predicted, points = predicted_distances(model, torch.from_numpy(flags[indices[part]]).to(args.device))
            loss = loss_of(model, predicted, torch.from_numpy(distances[part]).to(args.device),
                           torch.from_numpy(tours[part]).to(args.device))
            if settings["repellent_epochs"][0] <= epoch <= settings["repellent_epochs"][1]:
                loss = loss + settings["repellent"] * torch.exp(-torch.cdist(points, points)[:, apart]).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(part)
        schedule.step()
        print(f"epoch {epoch} loss {total / len(order):.4f}", flush=True)
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), schedule=schedule.state_dict(),
                        numpy=np.random.get_state(), order=order, epoch=epoch), saved + ".part")
        os.replace(saved + ".part", saved)
        if epoch in args.keep_epochs:
            torch.save(model.state_dict(), os.path.join(args.out, f"epoch{epoch:03d}.pt"))

    torch.save(model.state_dict(), os.path.join(args.out, "model.pt"))
    with open(os.path.join(args.out, "metrics.csv"), "w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("split", "regret", "optimal"))
        for split in ("val", "test"):
            regret, optimal = evaluate(model, load_split(args.data, split, flags), settings["batch"],
                                       settings["decode_seconds"], args.device)
            writer.writerow((split, repr(regret), repr(optimal)))
            print(f"{split} regret {regret:.4f} optimal tours {optimal:.3f}", flush=True)


if __name__ == "__main__":
    main()
