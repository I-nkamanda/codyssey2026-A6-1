"""Compare analytic gradients with central differences at smooth test points."""
import numpy as np

from engine.layers import Linear, ReLU, Sigmoid, Softmax, binary_cross_entropy, cross_entropy
from engine.optimizers import SGD
from engine.tensor import Tensor


def check(name, function, inputs, epsilon=1e-5):
    for item in inputs:
        item.grad = None
    function().backward()
    errors = []
    for item in inputs:
        analytic = item.grad.copy()
        numerical = np.zeros_like(item.data)
        for index in np.ndindex(item.data.shape):
            initial = item.data[index]
            try:
                item.data[index] = initial + epsilon
                high = float(function().data)
                item.data[index] = initial - epsilon
                low = float(function().data)
            finally:
                item.data[index] = initial
            numerical[index] = (high - low) / (2 * epsilon)
        errors.append(np.linalg.norm(analytic - numerical) /
                      max(np.linalg.norm(analytic) + np.linalg.norm(numerical), 1e-12))
    error = max(errors)
    print(f"{name:23} {error:.3e}")
    if not error < 1e-7:
        raise AssertionError(f"{name} relative error {error:.3e} exceeds tolerance.")
    return error


def run():
    rng = np.random.default_rng(7)
    x = Tensor([[.4, -.7, 1.2], [.3, 1.1, -.8]], True)
    bias = Tensor([1.4, 2., 2.8], True)
    weights = Tensor([[.2, .5], [1.3, -.4], [-.7, 1.9]], True)
    linear = Linear(3, 2, "xavier", rng)
    vector = Tensor([.3, -.5, .8], True)
    batched = Tensor(rng.normal(size=(2, 2, 3)), True)
    softmax_weights = np.array([.6, -.7, 2.1])
    cases = [
        ("arithmetic/broadcast", lambda: (((x * bias) + x - bias) / bias).sum(), [x, bias]),
        ("matrix multiplication", lambda: (x @ weights).sum(), [x, weights]),
        ("batched matmul", lambda: (batched @ weights).sum(), [batched, weights]),
        ("vector dot product", lambda: vector @ bias, [vector, bias]),
        ("matrix/vector", lambda: (x @ vector).sum(), [x, vector]),
        ("Linear", lambda: linear(x).sum(), [x, *linear.parameters()]),
        ("ReLU", lambda: ReLU()(x).sum(), [x]),
        ("Sigmoid", lambda: Sigmoid()(x).sum(), [x]),
        ("Softmax weighted", lambda: (Softmax()(x) * softmax_weights).sum(), [x]),
        ("Cross entropy", lambda: cross_entropy(x, [0, 2]), [x]),
        ("Binary cross entropy", lambda: binary_cross_entropy(x, np.ones_like(x.data)), [x]),
        ("shared graph", lambda: ((x * x) * (x + x)).sum(), [x]),
    ]
    maximum = max(check(*case) for case in cases)
    x.grad = None
    shared = (x * x).sum()
    shared.backward()
    shared.backward()
    np.testing.assert_allclose(x.grad, 4 * x.data)
    parameter = Tensor(2., True)
    optimizer = SGD([parameter], lr=.1)
    (parameter * parameter).backward()
    optimizer.step()
    np.testing.assert_allclose(parameter.data, 1.6)
    optimizer.zero_grad()
    assert parameter.grad is None
    print(f"All {len(cases)} checks passed. Maximum relative error: {maximum:.3e}")
    print("SGD update and gradient reset passed.")


if __name__ == "__main__":
    run()
