"""Read MNIST IDX by hand and run one epoch using the local NumPy engine."""
import argparse
import gzip
import json
from pathlib import Path
import struct
from urllib.request import urlretrieve

import numpy as np

from engine.layers import Linear, ReLU, cross_entropy
from engine.optimizers import Adam
from engine.tensor import Tensor

BASE = "https://storage.googleapis.com/cvdf-datasets/mnist/"


def read_idx(path):
    with gzip.open(path, "rb") as source:
        header = source.read(4)
        if len(header) != 4:
            raise ValueError(f"Truncated header: {path}")
        magic, dimensions = header[:3], header[3]
        if magic != b"\x00\x00\x08" or dimensions not in (1, 3):
            raise ValueError(f"Unexpected IDX format: {path}")
        sizes = struct.unpack(f">{dimensions}I", source.read(4 * dimensions))
        data = np.frombuffer(source.read(), dtype=np.uint8)
    if data.size != int(np.prod(sizes)):
        raise ValueError(f"Unexpected IDX payload size: {path}")
    return data.reshape(sizes)


def load_split(root, prefix, download):
    paths = [root / f"{prefix}-{kind}-ubyte.gz" for kind in ("images-idx3", "labels-idx1")]
    for path in paths:
        if not path.exists():
            if not download:
                raise FileNotFoundError(f"{path}. Supply the IDX files or use --download.")
            root.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".part")
            urlretrieve(BASE + path.name, temporary)
            temporary.replace(path)
    images, labels = map(read_idx, paths)
    if images.shape != (len(labels), 28, 28) or labels.ndim != 1:
        raise ValueError(f"Invalid shapes in {prefix} split.")
    return images, labels


def run(root, download, limit, output):
    images, labels = load_split(root, "train", download)
    test_images, test_labels = load_split(root, "t10k", download)
    rng = np.random.default_rng(42)
    train_rows = rng.permutation(len(labels))[:limit]
    hidden, final = Linear(784, 64, "he", rng), Linear(64, 10, "xavier", rng)
    optimizer = Adam((*hidden.parameters(), *final.parameters()), lr=.003)

    def forward(batch):
        return final(ReLU()(hidden(Tensor(batch.reshape(-1, 784) / 255.))))

    for start in range(0, len(train_rows), 128):
        batch = train_rows[start:start + 128]
        optimizer.zero_grad()
        cross_entropy(forward(images[batch]), labels[batch]).backward()
        optimizer.step()
    correct = 0
    for start in range(0, len(test_labels), 256):
        correct += int((forward(test_images[start:start+256]).data.argmax(axis=1)
                        == test_labels[start:start+256]).sum())
    result = {"epochs": 1, "train_rows": len(train_rows), "test_rows": len(test_labels), "correct": correct,
              "accuracy": correct / len(test_labels), "seed": 42}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--limit", type=int, default=12_000)
    parser.add_argument("--output", type=Path, default=Path("reports/mnist_metrics.json"))
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    run(args.data, args.download, args.limit, args.output)
