# my-autograd

A minimal, from-scratch scalar reverse-mode automatic differentiation engine in Python, accompanied by study notes and experiments.

## Repository Structure

```text
my-autograd/
│
├── README.md
│
├── notes/
│   ├── derivatives.md
│   ├── chain-rule.md
│   └── computational-graphs.md
│
├── experiments/
│   ├── numerical_derivatives.py
│   └── computational_graph.py
│
├── autograd/
│   └── engine.py
│
└── tests/
    └── test_engine.py
```

## Quick Start

Run the experiments:

```bash
python3 experiments/numerical_derivatives.py
python3 experiments/computational_graph.py
```

Run the tests:

```bash
python3 -m unittest discover -s tests -v
```

## Example

```python
from autograd.engine import Value

x = Value(2.0, label="x")
y = Value(-3.0, label="y")
z = (x * y + x ** 2).relu()

z.backward()
print(f"z = {z.data}, dz/dx = {x.grad}, dz/dy = {y.grad}")
```
