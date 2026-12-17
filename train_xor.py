"""Compare zero, unit-normal and He initialization on the four XOR inputs."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from engine.layers import Linear, ReLU, binary_cross_entropy
from engine.optimizers import Adam
from engine.tensor import Tensor


def run(output):
    features = Tensor([[0, 0], [0, 1], [1, 0], [1, 1]])
    labels = np.array([[0], [1], [1], [0]])
    output.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    results = {}
    for method in ("zero", "random", "he"):
        rng = np.random.default_rng(42)
        hidden = Linear(2, 16, method, rng)
        final = Linear(16, 1, method, rng)
        optimizer = Adam((*hidden.parameters(), *final.parameters()), lr=.05)
        losses, accuracies = [], []
        for epoch in range(101):
            optimizer.zero_grad()
            logits = final(ReLU()(hidden(features)))
            loss = binary_cross_entropy(logits, labels)
            losses.append(float(loss.data))
            accuracies.append(float(np.mean((logits.data > 0) == labels)))
            if epoch < 100:
                loss.backward()
                optimizer.step()
        reached = next((epoch for epoch, (loss, acc) in enumerate(zip(losses, accuracies))
                        if loss < .1 or acc >= .95), None)
        results[method] = {"epoch_0_loss": losses[0], "epoch_5_loss": losses[5], "epoch_50_loss": losses[50],
                           "epoch_100_loss": losses[100], "epoch_100_accuracy": accuracies[100],
                           "first_passing_epoch": reached}
        ax.plot(range(101), losses, label=method)
    ax.set(title="XOR loss by weight initialization", xlabel="Epoch", ylabel="Binary cross entropy")
    ax.legend()
    fig.savefig(output / "xor_initialization.png", dpi=145)
    plt.close(fig)
    assert abs(results["zero"]["epoch_50_loss"] - results["zero"]["epoch_0_loss"]) < 1e-12
    assert results["he"]["first_passing_epoch"] is not None
    (output / "xor_metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("figures"))
    run(parser.parse_args().output)
