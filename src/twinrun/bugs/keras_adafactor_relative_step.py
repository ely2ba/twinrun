"""Adafactor ignores relative_step=False. The learning rate still can't be higher than 1 / sqrt(number of updates)."""
import os

os.environ.setdefault("KERAS_BACKEND", "jax")

import keras
import numpy as np

import twinrun

LINK = None
SHOWS = "different"


def make(relative_step=True):
    model = keras.Sequential([keras.Input((6,)), keras.layers.Dense(8, activation="tanh"), keras.layers.Dense(1)])
    model.compile(optimizer=keras.optimizers.Adafactor(1.0, relative_step=relative_step), loss="mse")
    return model


def check():
    random = np.random.default_rng(0)
    batches = [(random.normal(size=(4, 6)).astype("float32"), random.normal(size=(4, 1)).astype("float32")) for _ in range(40)]
    return twinrun.check(make, batches, different=[{"relative_step": False}], skip=["restart", "running longer"])


if __name__ == "__main__":
    print(check())
