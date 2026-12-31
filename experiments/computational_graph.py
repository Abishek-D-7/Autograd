"""Walk through a small computational graph and inspect its gradients."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from autograd.engine import Value


def print_graph(root: Value, indent: int = 0) -> None:
    pad = "  " * indent
    label = f"{root.label}: " if root.label else ""
    op = f" [op='{root._op}']" if root._op else ""
    print(f"{pad}{label}data={root.data:.4f}, grad={root.grad:.4f}{op}")
    for child in sorted(root._prev, key=lambda v: (v.label, v.data)):
        print_graph(child, indent + 1)


def main() -> None:
    x = Value(2.0, label="x")
    y = Value(-3.0, label="y")
    b = Value(10.0, label="b")

    prod = x * y
    prod.label = "x*y"
    pre = prod + b
    pre.label = "pre"
    out = pre.tanh()
    out.label = "out"

    out.backward()

    print("Computational graph (after backward):")
    print_graph(out)


if __name__ == "__main__":
    main()
