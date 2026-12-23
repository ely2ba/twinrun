"""PolynomialDecay with a fractional power can return NaN at its end (JAX). The next update turns every weight into NaN."""
import os

os.environ.setdefault("KERAS_BACKEND", "jax")

import keras
import numpy as np

import twinrun

LINK = "https://github.com/keras-team/keras/issues/24711"
SHOWS = "running longer"


def make():
    schedule = keras.optimizers.schedules.PolynomialDecay(0.01, decay_steps=10, end_learning_rate=0.001, power=0.9)
    model = keras.Sequential([keras.Input((6,)), keras.layers.Dense(8, activation="tanh"), keras.layers.Dense(1)])
    model.compile(optimizer=keras.optimizers.Adam(schedule), loss="mse")
    return model


def check():
    random = np.random.default_rng(0)
    batches = [(random.normal(size=(4, 6)).astype("float32"), random.normal(size=(4, 1)).astype("float32")) for _ in range(10)]
    return twinrun.check(make, batches)


if __name__ == "__main__":
    print(check())
