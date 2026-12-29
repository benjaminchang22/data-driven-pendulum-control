"""True-dynamics rollouts and one-step state changes."""
import numpy as np

from pendulum_control.cartpole import CartPole, remap_angle


def rollout(initial_state, n_steps, force=0.0):
    """Simulate dynamics from initial_state for n_steps."""
    sys = CartPole(visual=False)
    sys.setState(initial_state)

    states = np.zeros((n_steps + 1, 4))
    states[0] = initial_state
    for i in range(n_steps):
        sys.performAction(force)
        states[i + 1] = sys.getState()
    return states


def step_delta(state, force=0.0):
    """One-step change in state X(T)-X(0) under force, with the angle difference wrapped to [-pi, pi]."""
    sys = CartPole(visual=False)
    sys.setState(list(state))
    sys.performAction(force)
    delta = np.array(sys.getState()) - np.array(state)
    delta[2] = remap_angle(delta[2])
    return delta
