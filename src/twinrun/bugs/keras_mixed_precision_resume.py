"""load_model() after mixed precision training loses the optimizer state, unless you set the policy again before loading."""
import os

os.environ.setdefault("KERAS_BACKEND", "jax")

import keras
import numpy as np

import twinrun

LINK = None
SHOWS = "restart"


def make():
    keras.config.set_dtype_policy("mixed_float16")
    model = keras.Sequential([keras.Input((6,)), keras.layers.Dense(8, activation="tanh"), keras.layers.Dense(1)])
    model.compile(optimizer=keras.optimizers.Adam(0.01), loss="mse")
    keras.config.set_dtype_policy("float32")   # a new process that only calls load_model never sets the policy
    return model


def check():
    random = np.random.default_rng(0)
    batches = [(random.normal(size=(4, 6)).astype("float32"), random.normal(size=(4, 1)).astype("float32")) for _ in range(8)]
    return twinrun.check(make, batches)


if __name__ == "__main__":
    print(check())
