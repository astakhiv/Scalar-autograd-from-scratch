# Scalar autograd from scratch

A tiny reverse-mode autograd engine and a multilayer perceptron built on top
of it, trained on a subset of MNIST. Written as a learning project to
understand backpropagation without any deep learning framework.

Inspired by Andrej Karpathy's
[micrograd](https://github.com/karpathy/micrograd).

## Files

- `engine.py`: the `Value` class (scalar autograd with `+`, `-`, `*`, `/`,
  `**`, `exp`, `tanh` and `backward()`), plus `Neuron`, `Layer` and `MLP`.
- `MNIST.py`: trains a 784 -> 16 -> 16 -> 10 MLP with plain SGD on 1000 MNIST
  training images and reports accuracy on 200 test images.

## Setup

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

```sh
python MNIST.py
```

The dataset is downloaded from the Hugging Face Hub on the first run. Every
operation is a Python object on scalars, so training is slow; that is the
point of the exercise, not a bug.

## Example

```python
from engine import Value

a = Value(2.0)
b = Value(3.0)
c = a * b + a**2
c.backward()

print(a.grad, b.grad)  # 7.0 2.0
```
