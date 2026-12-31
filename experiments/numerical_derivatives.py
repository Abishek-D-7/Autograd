"""Compare numerical finite-difference derivatives with analytic values."""

from __future__ import annotations

from collections.abc import Callable


def numerical_derivative(f: Callable[[float], float], x: float, h: float = 1e-6) -> float:
    """Approximate f'(x) using the central difference quotient."""
    return (f(x + h) - f(x - h)) / (2.0 * h)


def f(x: float) -> float:
    return 3.0 * x**2 - 4.0 * x + 5.0


def df_analytic(x: float) -> float:
    return 6.0 * x - 4.0


def main() -> None:
    points = [-3.0, -1.0, 0.0, 2.0, 5.0]
    print(f"{'x':>6} | {'analytic':>12} | {'numerical':>12} | {'abs error':>12}")
    print("-" * 52)
    for x in points:
        exact = df_analytic(x)
        approx = numerical_derivative(f, x)
        err = abs(exact - approx)
        print(f"{x:6.2f} | {exact:12.6f} | {approx:12.6f} | {err:12.3e}")


if __name__ == "__main__":
    main()
