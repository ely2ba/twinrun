"""LoRA can stop learning after load_model(), because both LoRA matrices are set to zero.

If both are zero, neither gets a gradient. With Adam, only the momentum from before still moves them. With SGD, or if you compile
the model again, they stay at zero."""
import os

os.environ.setdefault("KERAS_BACKEND", "jax")

import keras
import numpy as np

import twinrun

LINK = "https://github.com/keras-team/keras/pull/24029"      # sets them to zero on purpose, but doesn't mention training on
SHOWS = "restart"


def make():
    model = keras.Sequential([keras.Input((6,)), keras.layers.Dense(8, activation="tanh"), keras.layers.Dense(1)])
    model.layers[0].enable_lora(2)
    model.compile(optimizer=keras.optimizers.Adam(0.01), loss="mse")
    return model


def check():
    random = np.random.default_rng(0)
    batches = [(random.normal(size=(4, 6)).astype("float32"), random.normal(size=(4, 1)).astype("float32")) for _ in range(12)]
    return twinrun.check(make, batches)


if __name__ == "__main__":
    print(check())
