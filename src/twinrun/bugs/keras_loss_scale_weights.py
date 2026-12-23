"""optimizer.set_weights() in mixed precision doesn't restore Adam's step count and moments."""
import os
import pickle

os.environ.setdefault("KERAS_BACKEND", "jax")

import keras
import numpy as np

import twinrun

LINK = None
SHOWS = "restart"


class Training:
    def __init__(self):
        self.model = keras.Sequential([keras.Input((6,)), keras.layers.Dense(8, activation="tanh"), keras.layers.Dense(1)])
        self.model.compile(optimizer=keras.optimizers.LossScaleOptimizer(keras.optimizers.Adam(0.01)), loss="mse")
        self.model.optimizer.build(self.model.trainable_variables)

    def step(self, batch):
        self.model.train_on_batch(*batch)

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump((self.model.get_weights(), [np.asarray(v) for v in self.model.optimizer.variables]), f)

    def load(self, path):
        with open(path, "rb") as f:
            weights, optimizer = pickle.load(f)
        self.model.set_weights(weights)
        self.model.optimizer.set_weights(optimizer)


def check():
    random = np.random.default_rng(0)
    batches = [(random.normal(size=(4, 6)).astype("float32"), random.normal(size=(4, 1)).astype("float32")) for _ in range(8)]
    return twinrun.check(Training, batches)


if __name__ == "__main__":
    print(check())
