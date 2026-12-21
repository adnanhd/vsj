"""Write the 4x4 MNIST matching data of the paper into OUT/4x4_mnist_nonunique: 10,000 training, 1,000 validation and
1,000 test boards of 4x4 MNIST digits, each digit a 20x20 thumbnail centred in a 22x22 cell.

usage: python make_data.py --mnist DIR --out OUT
DIR holds the MNIST training files train-images-idx3-ubyte and train-labels-idx1-ubyte, gzipped or not. The digits come
from a fixed pool of 1,000 MNIST training digits, drawn with repetition by the generator of seed 2019. A board can have
several optimal matchings; the ones the paper trained on are read from data/4x4_labels.npz and checked to be optimal."""
import argparse
import gzip
import hashlib
import os

import numpy as np
import torch
from PIL import Image

from grid_matching import degree_rows, edge_costs, perfect_matchings

HERE = os.path.dirname(os.path.abspath(__file__))
K, CELL, THUMBNAIL, POOL, SEED = 4, 22, 20, 1000, 2019
SPLITS = (("train", 10000), ("val", 1000), ("test", 1000))
SHA256 = {
    "train_full_images.npy": "7397b42d13c85a45800f50d4e0e3d22715c85fd651f90100d4786b1fdd9a73dc",
    "train_board.npy": "b2e60c277f55f1e274b7644abb9d0b0b1139a859708c6d1b8052fdf745285bbe",
    "train_perfect_matching.npy": "d69ade29a947a42909a9b71db6fe7f1647df4070f7b7dd93852b37afa4fb29f9",
    "val_full_images.npy": "db11ad9b520d82811aa361409b9f0f2cdd093d477f58f5dca49834cc01bd2b73",
    "val_board.npy": "c68837d8ef25140d6ae69e9c57f3a68b57f413d696001a0d9147e2837f068379",
    "val_perfect_matching.npy": "46ed0381a3faf709d7995267bd4008aed80b4581394253c294f76aac90f98ba0",
    "test_full_images.npy": "6c1ee08a8cd3a47f3b6be05b2e7636fe93abf93e8c192f5aaa4b893fdfb69966",
    "test_board.npy": "c8e5f4dd7dbcc67575e52aeaa8fe3b47bf91389e49eda983c3ec0dd6f1f3b5e9",
    "test_perfect_matching.npy": "ca13ae246e9f2da1f4b1089ee5f502feacac24d68190e2c8e44a62dc057944a8",
}


def read_idx(folder, name, offset):
    """The bytes after the header of an MNIST idx file, gzipped or not."""
    for path, opener in ((os.path.join(folder, name + ".gz"), gzip.open), (os.path.join(folder, name), open)):
        if os.path.exists(path):
            with opener(path, "rb") as stream:
                return np.frombuffer(stream.read(), np.uint8, offset=offset)
    raise FileNotFoundError(f"no {name} or {name}.gz in {folder}")


def thumbnail(digit):
    """A 28x28 digit rescaled bilinearly to 20x20 and centred in a 22x22 cell."""
    cell = np.zeros((CELL, CELL), np.uint8)
    at = (CELL - THUMBNAIL) // 2
    cell[at:at + THUMBNAIL, at:at + THUMBNAIL] = np.asarray(
        Image.fromarray(digit).resize((THUMBNAIL, THUMBNAIL), Image.Resampling.BILINEAR))
    return cell


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mnist", required=True, help="folder of the MNIST training files")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    digits = read_idx(args.mnist, "train-images-idx3-ubyte", 16).reshape(-1, 28, 28)
    labels = read_idx(args.mnist, "train-labels-idx1-ubyte", 8)
    out = os.path.join(args.out, f"{K}x{K}_mnist_nonunique")
    os.makedirs(out, exist_ok=True)

    rng = np.random.default_rng(SEED)
    pool = rng.choice(len(digits), size=POOL, replace=False)
    cells, values = np.stack([thumbnail(d) for d in digits[pool]]), labels[pool]
    packed = np.load(os.path.join(HERE, "data", "4x4_labels.npz"))
    A, _ = degree_rows(K)
    for split, n in SPLITS:
        images = np.lib.format.open_memmap(os.path.join(out, f"{split}_full_images.npy"), mode="w+",
                                           dtype=np.float32, shape=(n, 1, K * CELL, K * CELL))
        boards = np.empty((n, K, K), np.float32)
        for i in range(n):
            pick = rng.integers(0, POOL, size=K * K)
            boards[i] = values[pick].reshape(K, K).astype(np.float32)
            images[i, 0] = cells[pick].reshape(K, K, CELL, CELL).transpose(0, 2, 1, 3).reshape(K * CELL, K * CELL)
        images.flush()
        del images
        matchings = np.unpackbits(packed[split], axis=1, count=A.shape[1]).astype(np.float32)
        costs = edge_costs(torch.from_numpy(boards)).double().numpy()
        optimal = (perfect_matchings(costs, K) * costs).sum(1)
        if not (np.all(matchings @ A.T == 1.0) and np.array_equal((matchings * costs).sum(1), optimal)):
            raise SystemExit(f"data/4x4_labels.npz does not hold optimal matchings of the {split} boards")
        np.save(os.path.join(out, f"{split}_board.npy"), boards)
        np.save(os.path.join(out, f"{split}_perfect_matching.npy"), matchings)
    for name, expected in SHA256.items():
        print(f"{name}\t{'ok' if sha256(os.path.join(out, name)) == expected else 'differs'}", flush=True)


if __name__ == "__main__":
    main()
