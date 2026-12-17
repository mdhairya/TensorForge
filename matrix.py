"""Rank-two tensors backed by TensorForge graph nodes."""
from tensorforge import Scalar


class Matrix:
    """Rectangular immutable layout preserving shared node identity."""

    def __init__(self, rows: list[list[float | Scalar]]):
        if not rows or not rows[0] or any(len(r) != len(rows[0]) for r in rows):
            raise ValueError("Expected rectangular nonempty rows")
        self.rows = tuple(tuple(map(Scalar.lift, r)) for r in rows)
        self.shape = len(rows), len(rows[0])

    def __matmul__(self, other: "Matrix") -> "Matrix":
        """Contract the inner dimension using differentiable dot products."""
        if self.shape[1] != other.shape[0]:
            raise ValueError("Incompatible inner dimensions")
        columns = list(zip(*other.rows))
        return Matrix([[sum(a*b for a, b in zip(row, col)) for col in columns]
                       for row in self.rows])

    def tanh(self) -> "Matrix":
        """Elementwise activation."""
        return Matrix([[x.tanh() for x in row] for row in self.rows])

    def total(self) -> Scalar:
        """Reduce both axes to a scalar loss."""
        return sum(x for row in self.rows for x in row)
