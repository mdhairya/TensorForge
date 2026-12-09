# TensorForge
A scalar reverse-mode autodiff engine and tiny neural network for learning how backpropagation works.

Run with Python 3.11 or newer. No dependencies are required.

```sh
python tensorforge.py
python -m unittest discover -v
```

Each scalar records weighted edges to its operands. Backward traverses the DAG in reverse topological order and accumulates contributions from shared nodes. The example trains a two-layer network on XOR. The tests compare analytical and central-difference gradients and verify XOR convergence.

`tensorforge.py` contains the engine, layers and example. `test_tensorforge.py` contains verification. The engine works on scalar first derivatives and keeps the graph in memory. It does not provide tensor acceleration.
