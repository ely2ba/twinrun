"""Freezing weights with masked, as the documentation of partition says, moves them in the wrong direction instead."""
import jax
import jax.numpy as jnp
import optax

import twinrun

LINK = "https://optax.readthedocs.io/en/latest/api/generated/optax.partition.html"
SHOWS = "loss goes down"

# "If you would like to not optimize some parameters, you may wrap optax.partition with optax.masked."
optimizer = optax.masked(optax.partition({"adam": optax.adam(1e-2), "sgd": optax.sgd(1e-2)},
                                         {"backbone": "sgd", "adapter": "adam", "head": "sgd"}),
                         {"backbone": False, "adapter": True, "head": True})      # optax.set_to_zero() is what freezes


@jax.jit
def update(params, state, x, y):
    def loss(p):
        return jnp.mean((x @ (p["backbone"] + p["adapter"]) + p["head"] - y) ** 2)
    value, grads = jax.value_and_grad(loss)(params)
    updates, state = optimizer.update(grads, state, params)
    return optax.apply_updates(params, updates), state, value


class Training:
    def __init__(self):
        self.params = {"backbone": jnp.ones((6, 1)), "adapter": jnp.zeros((6, 1)), "head": jnp.zeros(1)}
        self.opt_state = optimizer.init(self.params)

    def step(self, batch):
        self.params, self.opt_state, loss = update(self.params, self.opt_state, *batch)
        return loss


def check():
    keys = jax.random.split(jax.random.key(0), 24)
    batches = [(jax.random.normal(a, (4, 6)), jax.random.normal(b, (4, 1))) for a, b in zip(keys[:12], keys[12:])]
    return twinrun.check(Training, batches)


if __name__ == "__main__":
    print(check())
