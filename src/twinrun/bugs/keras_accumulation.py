"""Gradient accumulation clipped gradients and applied weight decay after every micro-batch instead of once per update."""
import os

os.environ.setdefault("KERAS_BACKEND", "jax")

import keras
import numpy as np

import twinrun

LINK = "https://github.com/keras-team/keras/issues/19990"
SHOWS = "accumulation"


def make(accumulate=3):
    model = keras.Sequential([keras.Input((6,)), keras.layers.Dense(8, activation="tanh"), keras.layers.Dense(1)])
    optimizer = keras.optimizers.AdamW(0.01, weight_decay=0.1, gradient_accumulation_steps=accumulate if accumulate > 1 else None)
    model.compile(optimizer=optimizer, loss="mse")
    return model


def check():
    random = np.random.default_rng(0)
    batches = [(random.normal(size=(4, 6)).astype("float32"), random.normal(size=(4, 1)).astype("float32")) for _ in range(9)]
    return twinrun.check(make, batches, accumulate=3)


if __name__ == "__main__":
    print(check())
