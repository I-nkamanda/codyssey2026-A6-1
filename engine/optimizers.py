"""Gradient descent and Adam update rules."""
import numpy as np


class SGD:
    def __init__(self, parameters, lr=0.01):
        self.parameters = tuple(dict.fromkeys(parameters))
        self.lr = lr

    def zero_grad(self):
        for parameter in self.parameters:
            parameter.grad = None

    def step(self):
        for parameter in self.parameters:
            if parameter.grad is not None:
                parameter.data -= self.lr * parameter.grad


class Adam(SGD):
    def __init__(self, parameters, lr=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8):
        super().__init__(parameters, lr)
        self.beta1, self.beta2, self.epsilon = beta1, beta2, epsilon
        self.moments = {p: [np.zeros_like(p.data), np.zeros_like(p.data), 0] for p in self.parameters}

    def step(self):
        for parameter in self.parameters:
            if parameter.grad is None:
                continue
            first, second, count = self.moments[parameter]
            count += 1
            first = self.beta1 * first + (1 - self.beta1) * parameter.grad
            second = self.beta2 * second + (1 - self.beta2) * parameter.grad**2
            corrected_first = first / (1 - self.beta1**count)
            corrected_second = second / (1 - self.beta2**count)
            parameter.data -= self.lr * corrected_first / (np.sqrt(corrected_second) + self.epsilon)
            self.moments[parameter] = [first, second, count]
