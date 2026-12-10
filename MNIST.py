import numpy as np
from datasets import load_dataset

from engine import MLP, Value


def preprocess(image: np.ndarray) -> list[float]:
    return (image.ravel() / np.float32(255)).tolist()


mlp = MLP(784, [16, 16, 10])

ds = load_dataset("ylecun/mnist").with_format("numpy")

train = ds["train"].shuffle(seed=0).select(range(1000))
test = ds["test"].select(range(200))

rate = 0.01
for image, label in zip(train["image"], train["label"]):
    want = [0.0 for _ in range(10)]
    want[label] = 1.0

    got = mlp(preprocess(image))

    loss = sum(((e - w) ** 2 for e, w in zip(got, want)), Value(0))

    mlp.zero_grad()

    loss.backward()

    for p in mlp.parameters():
        p.value -= rate * p.grad


correct = 0
for image, label in zip(test["image"], test["label"]):
    got = mlp(preprocess(image))

    pred = max(range(10), key=lambda i: got[i].value)
    correct += pred == label

print(correct / len(test))
