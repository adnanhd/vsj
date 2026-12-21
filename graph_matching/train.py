"""Train BB-GM on Pascal VOC-U with one configuration and one seed, evaluating after every epoch.

usage: python train.py --config CONFIG.json --seed 123 --data DIR --out RUN_DIR
CONFIG.json holds the config of a gm_rows.json entry: {"loss": "hamming" or "squared", "vsj_mu": null or mu}. Writes
RUN_DIR/metrics.json: per-class accuracy and F1 (%) of the last evaluation and their means over the 20 classes."""
import argparse
import json
import os
import time

import torch

from data import CLASSES, PascalVOCPairs, loader
from model import Net

TRAINING = dict(epochs=10, iterations=2000, batch=8, lr=2e-3, backbone_lr=2e-5, milestones=(2, 4, 6, 8, 10), gamma=0.5,
                eval_pairs=1000, log_every=20)
LOSSES = {"hamming": lambda y, gt: (y * (1.0 - gt) + (1.0 - y) * gt).mean(dim=0).sum(),
          "squared": lambda y, gt: ((y - gt) ** 2).mean(dim=0).sum()}


def to(batch, device):
    """The batch's tensors and graphs on the device."""
    return {key: [v.to(device) for v in value] if isinstance(value, list) else value.to(device)
            for key, value in batch.items()}


def counts(y, gt):
    """Matched true pairs, true pairs, false positives and false negatives of a batch of matchings."""
    return torch.stack([(y * gt).sum(), gt.sum(), (y * (1 - gt)).sum(), ((1 - y) * gt).sum()])


def evaluate(model, test, device):
    """Per-class accuracy (recall of the true pairs) and F1 over `eval_pairs` test pairs of each class."""
    model.eval()
    accuracy, f1 = [], []
    with torch.no_grad():
        for c in range(len(CLASSES)):
            test.dataset.cls = c
            total = torch.zeros(4, device=device)
            for batch in test:
                batch = to(batch, device)
                y = model(batch["images"], batch["points"], batch["counts"], batch["graphs"])
                total += counts(y, batch["matching"])
            tp, true, fp, fn = total
            precision, recall = tp / (tp + fp + 1e-7), tp / (tp + fn + 1e-7)
            accuracy.append(float(tp / true))
            f1.append(float(2 * precision * recall / (precision + recall + 1e-7)))
    test.dataset.cls = None
    model.train()
    return accuracy, f1


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--data", required=True, help="folder with annotations/, VOC2011/ and voc2011_pairs.npz")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    config = json.load(open(args.config))
    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    train = loader(PascalVOCPairs(args.data, "train", TRAINING["iterations"] * TRAINING["batch"]), TRAINING["batch"])
    test = loader(PascalVOCPairs(args.data, "test", TRAINING["eval_pairs"]), TRAINING["batch"], seed=args.seed)
    model = Net().to(device)
    backbone = {id(p) for p in model.backbone()}
    head = [p for p in model.parameters() if id(p) not in backbone]
    optimizer = torch.optim.Adam([dict(params=model.backbone(), lr=TRAINING["backbone_lr"]),
                                  dict(params=head, lr=TRAINING["lr"])])
    schedule = torch.optim.lr_scheduler.MultiStepLR(optimizer, TRAINING["milestones"], TRAINING["gamma"])
    loss_of, mu = LOSSES[config["loss"]], config.get("vsj_mu")
    history, start = [], time.time()
    for epoch in range(TRAINING["epochs"]):
        model.train()
        running = torch.zeros(5, device=device)
        for step, batch in enumerate(train, 1):
            batch = to(batch, device)
            optimizer.zero_grad()
            y = model(batch["images"], batch["points"], batch["counts"], batch["graphs"], batch["matching"], mu)
            loss = loss_of(y, batch["matching"])
            loss.backward()
            optimizer.step()
            running += torch.cat([loss.detach().reshape(1), counts(y.detach(), batch["matching"])])
            if step % TRAINING["log_every"] == 0:
                print(f"epoch {epoch} step {step} loss {float(running[0]) / TRAINING['log_every']:.4f} "
                      f"accuracy {float(running[1] / running[2]):.3f} {time.time() - start:.0f}s", flush=True)
                running.zero_()
        accuracy, f1 = evaluate(model, test, device)
        history.append(dict(epoch=epoch, accuracy=100 * sum(accuracy) / len(accuracy), f1=100 * sum(f1) / len(f1)))
        for c, a, f in zip(CLASSES, accuracy, f1):
            print(f"{c} = {a:.4f}, {f:.4f}")
        print(f"epoch {epoch} test accuracy {history[-1]['accuracy']:.2f} f1 {history[-1]['f1']:.2f}", flush=True)
        schedule.step()
    metrics = dict(config=config, seed=args.seed, accuracy=history[-1]["accuracy"], f1=history[-1]["f1"],
                   classes={c: dict(accuracy=100 * a, f1=100 * f) for c, a, f in zip(CLASSES, accuracy, f1)},
                   epochs=history, seconds=time.time() - start)
    json.dump(metrics, open(os.path.join(args.out, "metrics.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
