"""Random one-step training data from the simulator."""
import numpy as np

from pendulum_control.rollout import step_delta

# Default sampling ranges for [x, x_dot, theta, theta_dot]
DEFAULT_BOUNDS = [5, 10, np.pi, 15]


def gather(N, seed, bounds=DEFAULT_BOUNDS, force_max=None):
    """
    Sample N random states, advance each by one step, and return (X, Y).

    X holds the states, plus a random force in [-force_max, force_max] as a fifth column if force_max is given.
    Y holds the resulting changes in state.
    """
    np.random.seed(seed)
    include_force = force_max is not None
    n_inputs = 5 if include_force else 4

    X = np.zeros((N, n_inputs))       # state
    Y = np.zeros((N, 4))       # change in state

    for i in range(N):
        # Sample a random state in the given bounds
        state = np.array([np.random.uniform(-b, b) for b in bounds])
        # Sample a random force (or zero if no force range given)
        force = np.random.uniform(-force_max, force_max) if include_force else 0.0

        X[i, :4] = state
        if include_force:
            X[i, 4] = force
        Y[i] = step_delta(state, force)

    return X, Y
