# Figures

Every figure here is saved by a notebook. Running the notebook again overwrites its figures.

## Modelling

| Figure | Notebook | Shows |
|---|---|---|
| [one_step_contours.png](modelling/one_step_contours.png) | [02](../notebooks/modelling/02_one_step_dynamics.ipynb) | One-step changes in velocity over slices of the state space |
| [linear_model_rollout.png](modelling/linear_model_rollout.png) | [04](../notebooks/modelling/04_linear_model_rollouts.ipynb) | Linear model against the true dynamics: full rotation |
| [kernel_model_convergence.png](modelling/kernel_model_convergence.png) | [05](../notebooks/modelling/05_kernel_model.ipynb) | Test error against the number of basis functions and training points |
| [kernel_model_fitted_contours.png](modelling/kernel_model_fitted_contours.png) | [05](../notebooks/modelling/05_kernel_model.ipynb) | Predicted one-step changes in velocity |
| [kernel_model_error_contours.png](modelling/kernel_model_error_contours.png) | [05](../notebooks/modelling/05_kernel_model.ipynb) | Errors in those predictions |
| [linear_vs_kernel_model.png](modelling/linear_vs_kernel_model.png) | [05](../notebooks/modelling/05_kernel_model.ipynb) | Predicted against true velocity changes: linear and kernel models |
| [tuned_kernel_model_rollout.png](modelling/tuned_kernel_model_rollout.png) | [06](../notebooks/modelling/06_hyperparameter_tuning.ipynb) | Tuned kernel model against the true dynamics: full rotation |
| [sin_cos_linear_model_scan.png](modelling/sin_cos_linear_model_scan.png) | [07](../notebooks/modelling/07_sin_cos_features.ipynb) | Linear model with raw angle and with sine and cosine inputs: scan over angle |
| [sin_cos_linear_model_rollout.png](modelling/sin_cos_linear_model_rollout.png) | [07](../notebooks/modelling/07_sin_cos_features.ipynb) | The same two linear models: small oscillation |
| [force_model_error.png](modelling/force_model_error.png) | [08](../notebooks/modelling/08_modelling_applied_force.ipynb) | One-step error against applied force: linear and kernel models |
| [force_model_scan.png](modelling/force_model_scan.png) | [08](../notebooks/modelling/08_modelling_applied_force.ipynb) | Predicted change in angular velocity against applied force |
| [force_model_rollout.png](modelling/force_model_rollout.png) | [08](../notebooks/modelling/08_modelling_applied_force.ipynb) | Kernel model with applied force against the true dynamics |

## Control

| Figure | Notebook | Shows |
|---|---|---|
| [linear_policy_loss_1d.png](control/linear_policy_loss_1d.png) | [09](../notebooks/control/09_linear_policy.ipynb) | Loss as each linear gain is varied alone |
| [linear_policy_loss_2d.png](control/linear_policy_loss_2d.png) | [09](../notebooks/control/09_linear_policy.ipynb) | Loss as pairs of linear gains are varied |
| [linear_policy_swingup_failure.png](control/linear_policy_swingup_failure.png) | [09](../notebooks/control/09_linear_policy.ipynb) | Linear policies started from hanging: none balances |
| [linear_policy_balancing.png](control/linear_policy_balancing.png) | [10](../notebooks/control/10_robust_linear_policy.ipynb) | Linear policy balancing from starting angles of 0.1 to 0.7 rad |
| [linear_policy_truth_vs_model_trained.png](control/linear_policy_truth_vs_model_trained.png) | [11](../notebooks/control/11_linear_policy_learned_model.ipynb) | Linear policies trained on the true dynamics and on the learned model |
| [linear_policy_on_model_vs_truth.png](control/linear_policy_on_model_vs_truth.png) | [11](../notebooks/control/11_linear_policy_learned_model.ipynb) | The model-trained linear policy, run on the learned model and on the true dynamics |
| [switching_policy_swingup.png](control/switching_policy_swingup.png) | [13](../notebooks/control/13_switching_policy.ipynb) | Switching policy: swing-up and balance |
| [switching_policy_swingup.gif](control/switching_policy_swingup.gif) | [13](../notebooks/control/13_switching_policy.ipynb) | Animation of the same run |
| [kernel_policy_swingup.png](control/kernel_policy_swingup.png) | [14](../notebooks/control/14_kernel_policy.ipynb) | Kernel policy trained on the true dynamics: swing-up and balance |
| [kernel_policy_swingup.gif](control/kernel_policy_swingup.gif) | [15](../notebooks/control/15_kernel_policy_learned_model.ipynb) | Animation of the same policy, at half speed |
| [kernel_policy_truth_vs_model_trained.png](control/kernel_policy_truth_vs_model_trained.png) | [15](../notebooks/control/15_kernel_policy_learned_model.ipynb) | Kernel policies trained on the true dynamics and on the learned model |
