# Derivatives

The derivative of a function $f(x)$ measures its instantaneous rate of change with respect to $x$:

$$
f'(x) = \lim_{h \to 0} \frac{f(x + h) - f(x)}{h}
$$

## Numerical Approximation

When differentiating numerically, the **central difference** formula is more accurate than the forward difference:

$$
f'(x) \approx \frac{f(x + h) - f(x - h)}{2h}
$$

For a smooth function and small $h$ (e.g. `1e-6`), the truncation error shrinks to $O(h^2)$.

## Partial Derivatives

For a function of multiple variables $f(x, y)$, the partial derivative $\frac{\partial f}{\partial x}$ holds $y$ constant and measures how $f$ changes when only $x$ is perturbed.

## Common Rules

- **Constant:** $\frac{d}{dx} c = 0$
- **Power:** $\frac{d}{dx} x^n = n x^{n-1}$
- **Sum:** $\frac{d}{dx} (u + v) = \frac{du}{dx} + \frac{dv}{dx}$
- **Product:** $\frac{d}{dx} (u \cdot v) = v \frac{du}{dx} + u \frac{dv}{dx}$
- **Exponential:** $\frac{d}{dx} e^x = e^x$
- **Logarithm:** $\frac{d}{dx} \ln(x) = \frac{1}{x}$
- **Tanh:** $\frac{d}{dx} \tanh(x) = 1 - \tanh^2(x)$
- **ReLU:** $\frac{d}{dx} \max(0, x) = 1$ if $x > 0$, else $0$
