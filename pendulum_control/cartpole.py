r"""
Cart-pole simulator.

A cart of mass M moves along a track. A uniform rod of mass m and length l is hinged to it. The state
is [x, x_dot, theta, theta_dot], with theta = 0 when the rod is upright and pi when it hangs down.

The rod's centre of mass is at (x + l/2 sin(theta), l/2 cos(theta)), and its moment of inertia about
the hinge is m l^2 / 3. With an applied force F and viscous friction on the cart (b_c) and hinge (b_p),
Lagrange's equations give

    (M + m) x_ddot  +  (m l / 2) cos(theta) theta_ddot  =  F - b_c x_dot + (m l / 2) sin(theta) theta_dot^2
    (m l / 2) cos(theta) x_ddot  +  (m l^2 / 3) theta_ddot  =  (m g l / 2) sin(theta) - b_p theta_dot

`CartPole.accelerations` solves this pair of linear equations for x_ddot and theta_ddot.
"""
import matplotlib.pyplot as plt
import numpy as np

from pendulum_control.animation import CartPoleView

HANGING = (0.0, 0.0, np.pi, 0.0)


def remap_angle(theta, xp=np):
    """Shift theta by whole turns into [-pi, pi]. Angles already in that range are returned unchanged."""
    turns = xp.maximum(xp.ceil((abs(theta) - np.pi) / (2 * np.pi)), 0.0)
    return theta - xp.sign(theta) * turns * 2 * np.pi


def loss(state, xp=np, width=0.5):
    """Loss between 0 and 1: zero at the upright rest state, and near 1 far from it."""
    return 1 - xp.exp(-xp.dot(state, state) / (2 * width ** 2))


class CartPole:
    """Cart-pole driven by a horizontal force on the cart. Starts at rest, hanging down."""

    xp = np    # array library; the JAX version replaces this

    def __init__(self, visual=False):
        # Physical parameters (SI units)
        self.cart_mass = 0.5
        self.pole_mass = 0.5
        self.pole_length = 0.5
        self.gravity = 9.8
        self.cart_friction = 0.001
        self.pole_friction = 0.001
        self.max_force = 20.0

        # Each action is held for time_step, which is integrated in n_substeps smaller steps
        self.time_step = 0.1
        self.n_substeps = 50

        self.reset()
        self.visual = visual
        if visual:
            self._open_view()

    def reset(self):
        """Return to rest, hanging down."""
        self.setState(HANGING)

    def setState(self, state):
        self._state = tuple(state[i] for i in range(4))

    def getState(self):
        return self.xp.array(self._state)

    def remap_angle(self):
        """Shift the stored pole angle into [-pi, pi]."""
        x, x_dot, theta, theta_dot = self._state
        self._state = (x, x_dot, remap_angle(theta, self.xp), theta_dot)

    def loss(self):
        return loss(self.getState(), self.xp)

    def performAction(self, action=0.0):
        """Advance by one time step. The applied force is the action, limited smoothly to +/- max_force."""
        force = self.max_force * self.xp.tanh(action / self.max_force)
        self._state = self._integrate(self._state, force)
        if self.visual:
            self._refresh_view()

    def accelerations(self, x_dot, theta, theta_dot, force):
        """Solve the equations of motion for (x_ddot, theta_ddot)."""
        sin, cos = self.xp.sin(theta), self.xp.cos(theta)
        half_moment = self.pole_mass * self.pole_length / 2

        # [ total_mass  coupling ] [ x_ddot     ]   [ cart_force  ]
        # [ coupling    inertia  ] [ theta_ddot ] = [ pole_torque ]
        total_mass = self.cart_mass + self.pole_mass
        coupling = half_moment * cos
        inertia = self.pole_mass * self.pole_length ** 2 / 3
        cart_force = force - self.cart_friction * x_dot + half_moment * sin * theta_dot ** 2
        pole_torque = half_moment * self.gravity * sin - self.pole_friction * theta_dot

        determinant = total_mass * inertia - coupling ** 2
        x_ddot = (inertia * cart_force - coupling * pole_torque) / determinant
        theta_ddot = (total_mass * pole_torque - coupling * cart_force) / determinant
        return x_ddot, theta_ddot

    def _substep(self, state, force):
        """One semi-implicit Euler step: update the velocities, then move using the new velocities."""
        x, x_dot, theta, theta_dot = state
        h = self.time_step / self.n_substeps
        x_ddot, theta_ddot = self.accelerations(x_dot, theta, theta_dot, force)
        x_dot = x_dot + h * x_ddot
        theta_dot = theta_dot + h * theta_ddot
        return x + h * x_dot, x_dot, theta + h * theta_dot, theta_dot

    def _integrate(self, state, force):
        for _ in range(self.n_substeps):
            state = self._substep(state, force)
        return state

    def _open_view(self):
        plt.ion()
        self.fig, ax = plt.subplots(figsize=(8, 3.5))
        self.view = CartPoleView(ax, self.pole_length)
        self.view.update(self.getState())

    def _refresh_view(self):
        self.view.update(self.getState())
        self.fig.show()
        plt.pause(self.time_step)
