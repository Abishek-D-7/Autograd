"""Unit tests for the scalar autograd engine."""

from __future__ import annotations

import math
import unittest

from autograd.engine import Value


def finite_diff(fn, x: float, h: float = 1e-6) -> float:
    return (fn(x + h) - fn(x - h)) / (2.0 * h)


class TestValueEngine(unittest.TestCase):
    def test_add_and_mul(self) -> None:
        a = Value(2.0)
        b = Value(-3.0)
        c = a * b + a
        c.backward()

        self.assertAlmostEqual(c.data, -4.0)
        self.assertAlmostEqual(a.grad, -2.0)  # b + 1
        self.assertAlmostEqual(b.grad, 2.0)   # a

    def test_sub_div_and_reverse_ops(self) -> None:
        x = Value(4.0)
        y = (10.0 - x) / (2.0 + x)
        y.backward()

        expected = finite_diff(lambda v: (10.0 - v) / (2.0 + v), 4.0)
        self.assertAlmostEqual(y.data, 1.0)
        self.assertAlmostEqual(x.grad, expected, places=6)

    def test_power_and_shared_node_accumulation(self) -> None:
        x = Value(3.0)
        y = x**2 + 2.0 * x + x
        y.backward()

        self.assertAlmostEqual(y.data, 18.0)
        self.assertAlmostEqual(x.grad, 9.0)  # 2x + 3

    def test_relu(self) -> None:
        x = Value(-2.0)
        y = x.relu()
        y.backward()
        self.assertEqual(y.data, 0.0)
        self.assertEqual(x.grad, 0.0)

        a = Value(3.5)
        b = a.relu()
        b.backward()
        self.assertEqual(b.data, 3.5)
        self.assertEqual(a.grad, 1.0)

    def test_tanh(self) -> None:
        x = Value(0.5)
        y = x.tanh()
        y.backward()

        expected_grad = 1.0 - math.tanh(0.5) ** 2
        self.assertAlmostEqual(y.data, math.tanh(0.5))
        self.assertAlmostEqual(x.grad, expected_grad, places=7)

    def test_exp_and_log(self) -> None:
        x = Value(1.2)
        y = (x.exp() + 1.0).log()
        y.backward()

        expected = finite_diff(lambda v: math.log(math.exp(v) + 1.0), 1.2)
        self.assertAlmostEqual(x.grad, expected, places=6)

    def test_log_domain_error(self) -> None:
        with self.assertRaises(ValueError):
            Value(0.0).log()


if __name__ == "__main__":
    unittest.main()
