"""
JAX version of the cart-pole simulator, so that gradients can pass through whole trajectories.

The physics is shared with cartpole.py. Only the array library and the integration loop differ.
"""
import jax
import jax.numpy as jnp

from pendulum_control import cartpole


def remap_angle(theta):
    return cartpole.remap_angle(theta, jnp)


def loss(state):
    return cartpole.loss(state, jnp)


class CartPole(cartpole.CartPole):
    xp = jnp

    def _integrate(self, state, force):
        # jax.lax.scan compiles the loop once, instead of tracing every substep
        def substep(carry, _):
            return jnp.array(self._substep(carry, force)), None

        final, _ = jax.lax.scan(substep, jnp.array(state), xs=None, length=self.n_substeps)
        return tuple(final)
