"""PyDataset with several workers: the first evaluate() or fit() gets some batches twice and others never.

With shuffling, the default, that happens in every epoch. Without it, as here, mainly in the first."""
import os

os.environ.setdefault("KERAS_BACKEND", "jax")

import keras
import numpy as np

import twinrun

LINK = None
SHOWS = "same"


class Rows(keras.utils.PyDataset):
    def __init__(self, x, y, workers):
        super().__init__(workers=workers)
        self.x, self.y = x, y

    def __len__(self):
        return 20

    def __getitem__(self, i):
        return self.x[4 * i:4 * i + 4], self.y[4 * i:4 * i + 4]


class Training:
    def __init__(self, workers=1):
        self.workers = workers
        self.model = keras.Sequential([keras.Input((6,)), keras.layers.Dense(8, activation="tanh"), keras.layers.Dense(1)])
        self.model.compile(optimizer=keras.optimizers.SGD(0.01), loss="mse")

    def step(self, data):                          # one step is a whole fit() with three epochs
        self.model.fit(Rows(*data, self.workers), epochs=3, shuffle=False, verbose=0)


def check():
    random = np.random.default_rng(0)
    data = [(random.normal(size=(80, 6)).astype("float32"), random.normal(size=(80, 1)).astype("float32")) for _ in range(2)]
    return twinrun.check(Training, data, same=[{"workers": 4}])


if __name__ == "__main__":
    print(check())
