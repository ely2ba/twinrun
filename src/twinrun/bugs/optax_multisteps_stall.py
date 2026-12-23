"""apply_if_finite inside MultiSteps: after one bad batch, all later updates are skipped."""
import jax
import jax.numpy as jnp
import optax

import twinrun

LINK = "https://github.com/google-deepmind/optax/pull/1834"
SHOWS = "broken batch"

optimizer = optax.MultiSteps(optax.apply_if_finite(optax.adamw(0.01), max_consecutive_errors=1000), every_k_schedule=2)


@jax.jit
def update(params, state, x, y):
    grads = jax.grad(lambda p: jnp.mean((x @ p["w"] + p["b"] - y) ** 2))(params)
    updates, state = optimizer.update(grads, state, params)
    return optax.apply_updates(params, updates), state


class Training:
    def __init__(self):
        self.params = {"w": jnp.ones((6, 1)), "b": jnp.zeros(1)}
        self.opt_state = optimizer.init(self.params)

    def step(self, batch):
        self.params, self.opt_state = update(self.params, self.opt_state, *batch)


def check():
    keys = jax.random.split(jax.random.key(0), 24)
    batches = [(jax.random.normal(a, (4, 6)), jax.random.normal(b, (4, 1))) for a, b in zip(keys[:12], keys[12:])]
    return twinrun.check(Training, batches, accumulate=2)


if __name__ == "__main__":
    print(check())
