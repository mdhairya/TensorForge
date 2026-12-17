"""Broadcast binary scalar operations without copying graph leaves."""
from typing import Callable
from operator import add

from tensorforge import Scalar

Rows = list[list[Scalar]]


def shape(rows: Rows) -> tuple[int, int]:
    """Reject empty and ragged inputs."""
    if not rows or not rows[0] or any(len(r) != len(rows[0]) for r in rows):
        raise ValueError("Invalid shape")
    return len(rows), len(rows[0])


def broadcast(a: Rows, b: Rows, op: Callable[[Scalar, Scalar], Scalar] = add) -> Rows:
    """Share singleton nodes so backward reduces their gradients by summation."""
    h, w = shape(a)
    n, d = shape(b)
    for x, y in ((h, n), (w, d)):
        if x != y and min(x, y) != 1:
            raise ValueError("Incompatible axes")
    return [[op(a[i % h][j % w], b[i % n][j % d]) for j in range(max(w, d))]
            for i in range(max(h, n))]
