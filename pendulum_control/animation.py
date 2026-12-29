"""Drawing and animation of the cart-pole. Display only: nothing here affects the dynamics."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle, FancyBboxPatch
from scipy.interpolate import CubicHermiteSpline

CART_WIDTH, CART_HEIGHT, WHEEL_RADIUS = 0.30, 0.12, 0.03
CART_COLOUR, POLE_COLOUR, TIP_COLOUR, DARK = "#4C78A8", "#E45756", "#B23A48", "#333333"


class CartPoleView:
    """Draws the cart-pole on a matplotlib axis, with the pole at its true length."""

    def __init__(self, ax, pole_length=0.5, x_limits=(-2.0, 2.0)):
        self.ax = ax
        self.pole_length = pole_length

        ax.set_aspect("equal")
        ax.set_xlim(*x_limits)
        ax.set_ylim(-1.35 * pole_length, 1.35 * pole_length)
        ax.set_yticks([])
        ax.set_xlabel("cart position $x$ (m)")
        ax.spines[["left", "right", "top"]].set_visible(False)

        rail_height = -CART_HEIGHT / 2 - 2 * WHEEL_RADIUS
        ax.axhline(rail_height, color="0.6", lw=1.5, zorder=1)
        ax.axvline(0, color="0.85", ls="--", lw=1, zorder=0)

        self.cart = ax.add_patch(FancyBboxPatch(
            (-CART_WIDTH / 2, -CART_HEIGHT / 2), CART_WIDTH, CART_HEIGHT,
            boxstyle="round,pad=0,rounding_size=0.025", facecolor=CART_COLOUR, edgecolor=DARK, zorder=2))
        self.wheels = [ax.add_patch(Circle((0, rail_height + WHEEL_RADIUS), WHEEL_RADIUS,
                                           facecolor=DARK, zorder=3)) for _ in range(2)]
        self.trail, = ax.plot([], [], color=TIP_COLOUR, lw=1.5, alpha=0.3, zorder=3)
        self.pole, = ax.plot([], [], color=POLE_COLOUR, lw=5, solid_capstyle="round", zorder=4)
        self.tip, = ax.plot([], [], "o", color=TIP_COLOUR, ms=8, zorder=5)
        self.pivot, = ax.plot([], [], "o", color=DARK, ms=5, zorder=6)

    def tip_position(self, x, theta):
        return x + self.pole_length * np.sin(theta), self.pole_length * np.cos(theta)

    def update(self, state):
        """Move the drawing to state = [x, x_dot, theta, theta_dot], where theta = 0 is upright."""
        x, theta = float(state[0]), float(state[2])
        tip_x, tip_y = self.tip_position(x, theta)

        # Pan if the cart is about to leave the view
        left, right = self.ax.get_xlim()
        if not left + self.pole_length < x < right - self.pole_length:
            self.ax.set_xlim(x - (right - left) / 2, x + (right - left) / 2)

        self.cart.set_x(x - CART_WIDTH / 2)
        for wheel, offset in zip(self.wheels, (-0.3, 0.3)):
            wheel.set_center((x + offset * CART_WIDTH, wheel.get_center()[1]))
        self.pole.set_data([x, tip_x], [0, tip_y])
        self.tip.set_data([tip_x], [tip_y])
        self.pivot.set_data([x], [0])


def animate_rollout(states, dt=0.1, pole_length=0.5, title="", fps=30, speed=1.0):
    """
    Animate a rollout of shape (n_steps + 1, 4) sampled every dt seconds.

    The simulator records only one state per 0.1 s step, so frames in between are filled in for display
    with the cubic curve that matches the recorded positions and velocities at both ends of the step.
    """
    states = np.asarray(states, dtype=float)
    times = np.arange(len(states)) * dt
    frame_times = np.arange(0, times[-1], speed / fps)
    x_curve     = CubicHermiteSpline(times, states[:, 0], states[:, 1])
    theta_curve = CubicHermiteSpline(times, states[:, 2], states[:, 3])
    x, theta = x_curve(frame_times), theta_curve(frame_times)

    margin = pole_length + 0.2
    x_limits = (min(x.min(), -0.3) - margin, max(x.max(), 0.3) + margin)
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=80)
    view = CartPoleView(ax, pole_length, x_limits)
    ax.set_title(title)
    clock = ax.text(0.02, 0.95, "", transform=ax.transAxes, va="top", family="monospace")
    fig.tight_layout()

    def draw_frame(i):
        view.update([x[i], 0.0, theta[i], 0.0])
        recent = np.linspace(max(0, frame_times[i] - 0.4), frame_times[i], 40)     # path of the tip over the last 0.4 s
        view.trail.set_data(*view.tip_position(x_curve(recent), theta_curve(recent)))
        angle = (theta[i] + np.pi) % (2 * np.pi) - np.pi
        clock.set_text(f"t = {frame_times[i]:4.1f} s\nθ = {angle:+5.2f} rad")

    animation = FuncAnimation(fig, draw_frame, frames=len(frame_times), interval=1000 / fps)
    plt.close(fig)      # stops notebooks from also showing a static copy
    return animation
