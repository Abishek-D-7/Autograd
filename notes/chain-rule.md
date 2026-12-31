# The Chain Rule

The chain rule is the core mechanism behind backpropagation. If a quantity $L$ depends on $y$, and $y$ depends on $x$:

$$
\frac{dL}{dx} = \frac{dL}{dy} \cdot \frac{dy}{dx}
$$

## Intuition

Think of derivatives as local sensitivity multipliers:

- Moving $x$ by $\Delta x$ nudges $y$ by approximately $\frac{dy}{dx} \Delta x$.
- That nudge in $y$ shifts $L$ by approximately $\frac{dL}{dy} \Delta y$.
- Combining both steps multiplies the local derivatives along the path.

## Multivariable Case (Accumulation)

If $x$ influences $L$ through multiple paths $y_1, y_2, \dots, y_k$, the total derivative sums the contributions from every path:

$$
\frac{\partial L}{\partial x} = \sum_{i=1}^{k} \frac{\partial L}{\partial y_i} \frac{\partial y_i}{\partial x}
$$

In code, this is why backward functions always **accumulate** with `+=` instead of overwriting `=`:

```python
self.grad += out.grad * local_derivative
```
