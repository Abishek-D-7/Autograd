# Computational Graphs

A computational graph is a directed acyclic graph (DAG) that records every operation performed to compute an output value:

- **Nodes** represent values (`Value` objects holding `.data` and `.grad`).
- **Edges** represent dependencies from inputs (`_prev`) to the output node created by an operation (`_op`).

## Forward Pass

Evaluating an expression builds the graph dynamically from inputs to the final output. For example:

$$
z = (x \cdot y) + x
$$

1. `t = x * y`
2. `z = t + x`

Here `x` feeds into both `t` and `z`.

## Backward Pass (Reverse-Mode Autodiff)

To compute the derivative of the final scalar output $L$ with respect to every intermediate node:

1. Build a **topological ordering** of the graph so every child appears after all of its inputs.
2. Seed the output gradient: `L.grad = 1.0`.
3. Traverse the topological order in **reverse**, calling each node's `_backward()` closure to push gradients back to its parents.

Reverse-mode autodiff computes $\frac{\partial L}{\partial x_i}$ for **all** inputs $x_i$ in a single backward pass, making it ideal when there are many parameters and one scalar loss.
