"""CosineDecay: if you copy the warmup example from the documentation, the learning rate stays at 0."""
import os

os.environ.setdefault("KERAS_BACKEND", "jax")

import keras
import numpy as np

import twinrun

LINK = "https://keras.io/api/optimizers/learning_rate_schedules/cosine_decay/"
SHOWS = "weights move"


def make():
    schedule = keras.optimizers.schedules.CosineDecay(0, decay_steps=8, warmup_target=0.1, warmup_steps=4)
    model = keras.Sequential([keras.Input((6,)), keras.layers.Dense(8, activation="tanh"), keras.layers.Dense(1)])
    model.compile(optimizer=keras.optimizers.SGD(schedule), loss="mse")
    return model


def check():
    random = np.random.default_rng(0)
    batches = [(random.normal(size=(4, 6)).astype("float32"), random.normal(size=(4, 1)).astype("float32")) for _ in range(12)]
    return twinrun.check(make, batches)


if __name__ == "__main__":
    print(check())
