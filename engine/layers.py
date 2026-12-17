"""Trainable linear layers and activation functions."""
import numpy as np
from .tensor import Tensor


class Linear:
    def __init__(self, inputs, outputs, initialization="he", rng=None):
        rng = rng if rng is not None else np.random.default_rng()
        deviations = {"zero": 0., "random": 1., "he": np.sqrt(2 / inputs),
                      "xavier": np.sqrt(2 / (inputs + outputs))}
        if initialization not in deviations:
            raise ValueError(f"Unknown initialization: {initialization}")
        self.weight = Tensor(rng.normal(0, deviations[initialization], (inputs, outputs)), True)
        self.bias = Tensor(np.zeros(outputs), True)

    def __call__(self, x):
        return Tensor.as_tensor(x) @ self.weight + self.bias

    def parameters(self):
        return (self.weight, self.bias)


class ReLU:
    def __call__(self, x):
        x = Tensor.as_tensor(x)
        return Tensor.operation(np.maximum(0, x.data), (x, lambda g: g * (x.data > 0)))


class Sigmoid:
    def __call__(self, x):
        x = Tensor.as_tensor(x)
        z = np.exp(-np.abs(x.data))
        p = np.where(x.data >= 0, 1 / (1 + z), z / (1 + z))
        return Tensor.operation(p, (x, lambda g: g * p * (1 - p)))


class Softmax:
    def __call__(self, x):
        x = Tensor.as_tensor(x)
        z = np.exp(x.data - x.data.max(axis=-1, keepdims=True))
        p = z / z.sum(axis=-1, keepdims=True)
        return Tensor.operation(p, (x, lambda g: p * (g - (p * g).sum(axis=-1, keepdims=True))))


def cross_entropy(logits, labels):
    """Mean cross entropy, using logits to avoid log(0) for extreme values."""
    scores = logits.data
    labels = np.asarray(labels)
    if scores.ndim != 2 or labels.shape != (len(scores),) or not len(scores):
        raise ValueError("Expected a non-empty batch of logits and one label per item.")
    if not np.issubdtype(labels.dtype, np.integer) or (labels < 0).any() or (labels >= scores.shape[1]).any():
        raise ValueError("Labels must be integer class indices.")
    shifted = scores - scores.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    normalizer = exp.sum(axis=1, keepdims=True)
    rows = np.arange(len(scores))
    loss = (np.log(normalizer[:, 0]) - shifted[rows, labels]).mean()
    derivative = exp / normalizer
    derivative[rows, labels] -= 1
    return Tensor.operation(loss, (logits, lambda g: g * derivative / len(scores)))


def binary_cross_entropy(logits, labels):
    labels = np.asarray(labels)
    if labels.shape != logits.data.shape or labels.size == 0:
        raise ValueError("Binary targets must have the same non-empty shape as the logits.")
    values = logits.data
    loss = (np.logaddexp(0, values) - labels * values).mean()
    probability = Sigmoid()(Tensor(values)).data
    return Tensor.operation(loss, (logits, lambda g: g * (probability - labels) / labels.size))
