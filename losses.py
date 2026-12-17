"""Differentiable scalar functions."""
import math

from tensorforge import Scalar


def exp(x: Scalar) -> Scalar:
    """Exponential with its own value as derivative."""
    y = math.exp(x.value)
    return Scalar(y, ((x, y),))


def log(x: Scalar) -> Scalar:
    """Natural logarithm for positive inputs."""
    return Scalar(math.log(x.value), ((x, 1/x.value),))


def softplus(x: Scalar) -> Scalar:
    """Stable log(1 + exp(x)) with sigmoid derivative."""
    v = x.value
    tail = math.exp(-abs(v))
    slope = (1 if v >= 0 else tail)/(1+tail)
    return Scalar(max(v, 0)+math.log1p(tail), ((x, slope),))


def binary_loss(logit: Scalar, target: int) -> Scalar:
    """Binary cross entropy directly from a logit."""
    if target not in (0, 1):
        raise ValueError("Expected a binary target")
    return softplus(-logit if target else logit)
