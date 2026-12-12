# MIT ML — SGD & Regularization

## 1. Goodness of Fit & Intrinsic Plausibility

**Goodness of Fit:** How well a hypothesis fits the observed training data.

**Intrinsic Plausibility:** How reasonable a hypothesis is independently of how well it fits the training data.

Under L2 regularization, smaller weight norms indicate less excessive feature dependence.

| Aspect | Goodness of Fit | Intrinsic Plausibility |
| --- | --- | --- |
| Focus | Training data fit | Model reasonableness |
| Measurement | Loss function | Regularization |
| SVM component | Hinge loss | L2 regularization |
| Purpose | Accurate predictions | Encourage generalization |
| Excessive emphasis | Risk of overfitting | Risk of underfitting |

## 2. Regularization & Generalization

- **Underfitting:** Model is too simple.
- **Overfitting:** Model is too complex.
- **Optimal complexity:** Minimizes validation loss among the models considered.

The regularization parameter $`\lambda`$ controls the trade-off between data fit and model complexity.

```math
\mathrm{Margin\ Width}=\frac{2}{\Vert\theta\Vert}
```

Larger regularization strength encourages smaller weight norms and wider margin boundaries (for nonzero weights).

## 3. SVM Objective Function

For simplicity, omit the offset.

```math
J(\theta)=\underbrace{\frac{1}{N}\sum_{i=1}^{N}L_h(z_i)}_{\mathrm{Badness\ of\ Fit}}+\underbrace{\frac{\lambda}{2}\Vert\theta\Vert^2}_{\mathrm{Intrinsic\ Implausibility}}
```

```math
z_i=y_i\theta^Tx_i
```

```math
L_h(z_i)=\max(0,1-z_i)
```

**Objective Function = Average Hinge Loss + Regularization**

## 4. Stochastic Gradient Descent (SGD)

Individual objective function:

```math
J_i(\theta)=L_h(z_i)+\frac{\lambda}{2}\Vert\theta\Vert^2
```

Randomly select one training sample and update the parameters:

```math
\theta\leftarrow\theta-\eta_t\nabla J_i(\theta)
```

Under uniform sampling, the stochastic gradient is an unbiased estimator of the full gradient where differentiable:

```math
E[\nabla J_i(\theta)]=\nabla J(\theta)
```

SGD reduces computational cost per update but introduces randomness. At nondifferentiable points, use a subgradient.

## 5. Learning Rate Conditions

| Condition | Formula | Purpose |
| --- | --- | --- |
| Goes to zero | $`\eta_t\to0`$ | Stabilize parameters |
| Infinite sum | $`\sum_t\eta_t=\infty`$ | Maintain optimization progress |
| Square-summable | $`\sum_t\eta_t^2<\infty`$ | Control accumulated noise |

A valid learning rate schedule:

```math
\eta_t=\frac{1}{1+t}
```

General form (starting at t = 1):

```math
\eta_t=\frac{1}{t^p},\qquad \frac{1}{2}<p\leq1
```

**Key intuition:** Infinite cumulative step size but finite cumulative noise variance under suitable assumptions. Additional optimization assumptions are needed for convergence.

## 6. SVM Gradient Calculation

**Hinge loss subgradient:**

```math
g_h=\begin{cases}
0,&z_i\geq1\\
-y_ix_i,&z_i<1
\end{cases}
```

Choose the zero subgradient at the boundary $`z_i=1`$.

**Regularization gradient:**

```math
\nabla_\theta R=\lambda\theta
```

**Combined subgradient:**

```math
g_i=\begin{cases}
\lambda\theta,&z_i\geq1\\
-y_ix_i+\lambda\theta,&z_i<1
\end{cases}
```

## 7. Final SVM SGD Update

```math
\theta\leftarrow\begin{cases}
(1-\eta_t\lambda)\theta,&z_i\geq1\\
(1-\eta_t\lambda)\theta+\eta_ty_ix_i,&z_i<1
\end{cases}
```

**SGD Update = Weight Decay + Conditional Margin Correction**

| Aspect | Weight Decay | Margin Correction |
| --- | --- | --- |
| Source | Regularization | Hinge loss |
| Formula | $`(1-\eta_t\lambda)\theta`$ | $`\eta_ty_ix_i`$ |
| Condition | Every iteration | $`z_i<1`$ |
| Purpose | Encourage a larger margin | Improve data fit |
| Effect | Shrink weight norm with an appropriate step size | Address insufficient functional margin |
| Related concept | Intrinsic plausibility | Goodness of fit |

Margin correction counterbalances weight decay when the functional margin is insufficient. The combined update need not reduce the weight norm.

## 8. Final Memory Note

| Goodness of Fit | Intrinsic Plausibility |
| --- | --- |
| Hinge loss | L2 regularization |
| Margin correction | Weight decay |
| Better data fit | Larger margin encouraged |

**Key takeaway:** Regularized optimization balances goodness of fit and intrinsic plausibility to improve generalization. SGD optimizes this objective through weight decay and conditional margin correction.

