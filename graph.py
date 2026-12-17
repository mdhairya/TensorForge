"""Dependency-free graph inspection."""
from tensorforge import Scalar


def dot(root: Scalar) -> str:
    """Export one vertex per identity and one edge per operand occurrence."""
    ids = {root: 0}
    queue = [root]
    lines = ["digraph gradients {", "  rankdir=LR;"]
    for node in queue:
        dst = ids[node]
        label = f"value={node.value:.6g} grad={node.grad:.6g}"
        lines.append(f'  n{dst} [label="{label}"];')
        for slot, (parent, slope) in enumerate(node.edges):
            if parent not in ids:
                ids[parent] = len(ids)
                queue.append(parent)
            src = ids[parent]
            lines.append(f'  n{src} -> n{dst} [label="{slot}: {slope:.6g}"];')
    return "\n".join(lines + ["}"])
