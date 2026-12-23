"""clip_by_global_norm in float16 overflows if the gradient norm is above 256, and then sets every update to zero."""
import jax
import jax.numpy as jnp
import optax

import twinrun

LINK = "https://github.com/google-deepmind/optax/issues/1821"
SHOWS = "weights move"

optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.sgd(0.01))


@jax.jit
def update(params, state, x, y):
    grads = jax.grad(lambda p: jnp.mean((x @ p["w"] - y) ** 2))(params)
    updates, state = optimizer.update(grads, state, params)
    return optax.apply_updates(params, updates), state


class Training:
    def __init__(self):
        self.params = {"w": jnp.ones((6, 1), jnp.float16)}
        self.opt_state = optimizer.init(self.params)

    def step(self, batch):
        self.params, self.opt_state = update(self.params, self.opt_state, *batch)


def check():
    x = jax.random.normal(jax.random.key(0), (12, 4, 6), jnp.float16) + 5
    return twinrun.check(Training, [(x[i], jnp.zeros((4, 1), jnp.float16)) for i in range(12)])


if __name__ == "__main__":
    print(check())
