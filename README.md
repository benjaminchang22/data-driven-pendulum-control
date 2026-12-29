# Data-driven pendulum control

Balancing an inverted pendulum on a cart, and swinging it up from rest, using a model of its dynamics learned from data.

| Switching policy (real time) | Kernel policy (half speed) |
|:---:|:---:|
| ![Switching policy swinging the pole up](figures/control/switching_policy_swingup.gif) | ![Kernel policy swinging the pole up](figures/control/kernel_policy_swingup.gif) |

*Both policies shown here were trained on the true simulator. A kernel policy trained on the learned model also swings the pole up: see [Control](#control).*

A cart moves along a track with a pole hinged to it. One horizontal force must control both the cart and the pole, and the motion is strongly nonlinear. This project has two stages:

1. **Modelling.** Learn how the state changes over a 0.1 s step, using only simulated state observations and not the equations of motion.
2. **Control.** Optimise feedback policies by gradient descent through simulated trajectories, first on the true simulator and then on the learned model.

## Method

The state is $X = [x, \dot x, \theta, \dot\theta]$: cart position and velocity, and pole angle and angular velocity. The pole is upright at $\theta = 0$ and hangs down at $\theta = \pi$.

**Learned model.** The model predicts the one-step change $\Delta Y = X(T) - X(0)$. The starting point is a linear map. The main model is regularised regression on $M$ Gaussian basis functions $K$, centred on a subset of the $N$ training states:

$$\Delta Y(X) = \sum_{i=1}^{M} \alpha_i K(X, X_i), \qquad \alpha = (K_{MN}K_{NM} + \lambda K_{MM})^{-1} K_{MN} Y$$

The kernel length scales and $\lambda$ are tuned on validation error with JAX gradients and L-BFGS-B from several starting points. The angle enters as $(\sin\theta, \cos\theta)$, which makes the model periodic.

**Policies.** A policy maps the state to a force. Its parameters minimise a loss summed along a trajectory, which is small only when the cart is centred and still and the pole is upright and still:

$$L = \sum_t \left[1 - \exp\left(-\tfrac{1}{2}\sum_j (X_{t,j}/\sigma_{l,j})^2\right)\right]$$

Gradients pass through the whole trajectory, using a JAX version of the simulator or the learned model. The policies compared are linear, linear with nonlinear features, switching between two linear policies, and a weighted sum of Gaussian basis functions (the kernel policy).

## Results

### Modelling

| Model | Test RMSE, one step | Accurate for: small swing | Accurate for: full rotation |
|---|---:|---:|---:|
| Linear | 1.02 | 1.4 s | 0.2 s |
| Gaussian kernel, scanned hyperparameters | 0.30 | at least 6 s* | 0.6 s |
| Gaussian kernel, gradient-tuned | 0.019 | at least 25 s* | 4.1 s |
| Gaussian kernel, gradient-tuned, $\sin\theta, \cos\theta$ inputs | 0.017 | at least 25 s* | 9.9 s |

RMSE is taken over all four state components on 500 unseen random states. "Accurate for" is the time until the error between predicted and true trajectories, scaled by the standard deviation of each component, first exceeds 1. *The prediction was still accurate when the test ended.

These are the results saved in the notebooks. The two longest full-rotation times are not reliable measurements, because small differences in where the tuning stops change them a lot. Even rounding differences are enough. In reruns with different package versions, thread counts and rounding, they ranged from 3.3 to 12.3 s for the first tuned model and from 2.1 to 16.3 s for the second. The reruns therefore do not show which tuned model predicts full rotation for longer.

The tuning also found a symmetry of the system: it made the length scale for cart position very large, so the model almost ignores $x$, which has no effect on the dynamics.

![Predicted against true one-step velocity changes for the linear and kernel models](figures/modelling/linear_vs_kernel_model.png)

*Predicted against true one-step changes in velocity. The kernel model here uses the scanned hyperparameters.*

### Control

| Policy | Optimised on | Outcome on the true dynamics |
|---|---|---|
| Linear | True dynamics | Balances from starting angles up to 0.7 rad, having been trained up to 0.5 rad |
| Linear | Learned model | Balances from up to 0.6 rad, with more overshoot |
| Linear | True dynamics, from hanging | No swing-up and balance found in 100 configurations |
| Linear with nonlinear features | True dynamics, from hanging | No swing-up and balance found in 100 configurations |
| Switching (swing-up, coast, balance) | Reuses two linear policies | Swings up in 5.3 s, then balances |
| Kernel | True dynamics | Swings up and balances in under 1 s, and returns the cart to the centre |
| Kernel | Learned model, starting from the policy above | Swings up and balances in just over 1 s, with the cart about 4 cm off centre |

The kernel policies may use up to 40 N. The switching policy uses at most 5 N, and the two balancing policies at the top of the table 20 N.

The learned-model linear policy also has its output limited smoothly to ±40 N before the 20 N limit, which keeps it within the model's training range. Without that extra step it also balances from 0.7 rad. The policy trained on the true dynamics recovers from larger angles either way.

![Kernel policies trained on the true dynamics and on the learned model](figures/control/kernel_policy_truth_vs_model_trained.png)

*Swing-up from hanging on the true dynamics, for kernel policies trained on the true dynamics (blue) and on the learned model (red).*

### Limitations

- The failed searches do not prove that a single linear policy cannot swing the pole up and balance it.
- The swing-up policies were tested only from the hanging position at rest.
- The simulations have no measurement or process noise.
- Training the kernel policy on the learned model is sensitive to that model. With the pinned package versions, a rerun gave a similar policy to the saved one. With newer versions, the tuning gave a less accurate model, and the policy trained on it did not work.
- The notebooks call optimisation on the learned model "model predictive control" (MPC), following the project brief. The policy is optimised once, offline. It is not re-optimised at each time step, as in receding-horizon MPC.

## Running the code

Python 3.11 or later is needed. The notebooks were checked with Python 3.13. `requirements.txt` pins the package versions, because the tuning results depend on them. The results can still differ slightly between machines.

```bash
git clone https://github.com/benjaminchang22/data-driven-pendulum-control.git
cd data-driven-pendulum-control
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab notebooks             # then open modelling/ or control/
```

The notebooks are saved with their outputs, so they can be read without being run. Each one runs on its own, from top to bottom. If the tuning in notebooks 6 to 8 is very slow, set the environment variable `OPENBLAS_NUM_THREADS=1` before starting Jupyter. The policy searches in notebooks 9 to 12 and 14 are slow. Except in notebook 12, the main plots use saved parameters and can be run without the search.

To watch the simulator live, run this as a script:

```python
from pendulum_control.cartpole import CartPole

system = CartPole(visual=True)
system.setState([0.0, 0.0, 0.1, 0.0])    # pole just off upright
for _ in range(100):
    system.performAction(0.0)            # no applied force
```

## Contents

```
notebooks/modelling/   01-08: learning the dynamics from data
notebooks/control/     09-15: optimising policies
figures/modelling/     plots saved by notebooks 01-08
figures/control/       plots and animations saved by notebooks 09-15
pendulum_control/      simulator (NumPy and JAX versions), data generation and animation
```

[figures/README.md](figures/README.md) lists every figure and the notebook that makes it.

**Modelling**

| Notebook | Topic |
|---|---|
| [01](notebooks/modelling/01_free_dynamics.ipynb) | Free motion of the cart and pole |
| [02](notebooks/modelling/02_one_step_dynamics.ipynb) | How the state changes over one step |
| [03](notebooks/modelling/03_linear_model.ipynb) | Linear model: fit |
| [04](notebooks/modelling/04_linear_model_rollouts.ipynb) | Linear model: predicted trajectories |
| [05](notebooks/modelling/05_kernel_model.ipynb) | Gaussian-kernel model |
| [06](notebooks/modelling/06_hyperparameter_tuning.ipynb) | Gradient-based hyperparameter tuning |
| [07](notebooks/modelling/07_sin_cos_features.ipynb) | Sine and cosine angle inputs |
| [08](notebooks/modelling/08_modelling_applied_force.ipynb) | Adding the applied force to the model |

**Control**

| Notebook | Topic |
|---|---|
| [09](notebooks/control/09_linear_policy.ipynb) | Linear policy: loss and optimisation |
| [10](notebooks/control/10_robust_linear_policy.ipynb) | Linear policy: range of starting angles |
| [11](notebooks/control/11_linear_policy_learned_model.ipynb) | Linear policy trained on the learned model |
| [12](notebooks/control/12_nonlinear_feature_policy.ipynb) | Linear policy with nonlinear features |
| [13](notebooks/control/13_switching_policy.ipynb) | Switching policy |
| [14](notebooks/control/14_kernel_policy.ipynb) | Kernel policy trained on the true dynamics |
| [15](notebooks/control/15_kernel_policy_learned_model.ipynb) | Kernel policy trained on the learned model |

## Origins and acknowledgements

This began as my individual project for SF3 Machine Learning, a third-year project in the Department of Engineering, University of Cambridge (Easter Term 2026). The course supplied the project brief and a cart-pole simulator. The brief set the sequence of tasks up to notebook 11, and suggested nonlinear policies as an extension. This repository is not an official University publication.

The simulator here is a rewrite, with the equations of motion derived from the mechanics of a uniform rod hinged to a cart. It keeps the course simulator's physical parameters, integration scheme and method names, so that the results can be compared directly. The two agree to rounding error over a single step. The course simulator was itself based on [python-rl](https://github.com/amarack/python-rl) and [PyBrain](https://github.com/pybrain/pybrain).

## Licence

[MIT](LICENSE).
