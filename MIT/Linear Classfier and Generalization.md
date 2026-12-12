**Topics:** Perceptron, margins, loss functions, regularization, and optimization  

## 1. Linear Classifier

```math
f(x)=\theta^Tx+\theta_0,\qquad h(x)=\mathrm{sign}(f(x))
```

- $`x`$: feature vector; $`y\in\{-1,+1\}`$: true label.
- $`\theta`$: weight vector, normal to the decision boundary.
- $`\theta_0`$: offset (bias), controlling boundary position for fixed $`\theta`$.
- Decision boundary: $`\theta^Tx+\theta_0=0`$. It passes through the origin if $`\theta_0=0`$ and $`\theta\ne0`$.

## 2. Perceptron Algorithm 

**Functional margin (leeway):**

```math
z=y(\theta^Tx+\theta_0)
```

| Condition | Meaning |
|---|---|
| $`z>0`$ | Correct classification |
| $`z=0`$ | On the decision boundary |
| $`z<0`$ | Incorrect classification |

Initialize parameters to zero. For each training example, update if $`z\leq0`$:

- Without offset: $`\theta\leftarrow\theta+yx`$.
- With offset: $`\theta\leftarrow\theta+yx`$, $`\theta_0\leftarrow\theta_0+y`$.

**Key property (derived):** With offset, the updated example's margin becomes

```math
z_{new}=z_{old}+\Vert x\Vert^2+1.
```

Its training error can decrease or remain unchanged, but cannot increase. Other examples may become misclassified.

## 3. Dot Product and Projection

```math
a^Tb=\sum_j a_jb_j=\Vert a\Vert\Vert b\Vert\cos\phi
```

Scalar projection of $`b`$ onto the direction of $`a\ne0`$:

```math
\mathrm{comp}_a(b)=\frac{a^Tb}{\Vert a\Vert}
```

Example: $`a=(4,0)`$, $`b=(3,4)`$. Dot product = 12; scalar projection = 3.

## 4. Point-to-Hyperplane Distance 

For $`\theta\ne0`$, the perpendicular distance from a point $`x`$ to the decision boundary is

```math
\boxed{d(x)=\frac{\lvert\theta^Tx+\theta_0\rvert}{\Vert\theta\Vert}}
```

The label-signed geometric margin is $`z/\Vert\theta\Vert`$ (derived). Unlike the functional margin, it is invariant to positive rescaling of both parameters.

## 5. Large Margin Classification

| Boundary | Equation |
|---|---|
| Positive margin | $`f(x)=1`$ |
| Decision boundary | $`f(x)=0`$ |
| Negative margin | $`f(x)=-1`$ |

```math
\boxed{\mathrm{Single\ margin}=\frac{1}{\Vert\theta\Vert},\qquad \mathrm{Total\ width}=\frac{2}{\Vert\theta\Vert}}
```

- All three boundaries share the same normal vector and are parallel.
- Smaller weight norm means wider margin boundaries, provided classification requirements are considered.
- Large margins improve robustness to small input perturbations.
- Maximizing $`1/\Vert\theta\Vert`$ is equivalent to minimizing $`\frac12\Vert\theta\Vert^2`$ under the same feasible constraints and $`\theta\ne0`$.

## 6. Loss Functions 

| Property | Perceptron loss (MIT) | Hinge loss |
|---|---|---|
| Formula | $`\max(1,1-z)`$ | $`\max(0,1-z)`$ |
| Minimum | 1 | 0 |
| Update condition | $`z\leq0`$ | $`z<1`$ |
| Nondifferentiable point | $`z=0`$ | $`z=1`$ |
| Loss-only update | $`\eta yx`$ | $`\eta yx`$ |

MIT's perceptron loss differs from the conventional $`\max(0,-z)`$ by a constant of 1; their minimizers are identical.

Hinge loss penalizes both misclassification and correct classification with insufficient functional margin. At the kink, the subgradient with respect to $`z`$ can be any value in $`[-1,0]`$. The update conventions above choose an update at the perceptron kink and no update at the hinge kink.

## 7. Regularization 

L2 regularization penalizes large weights:

```math
R(\theta)=\frac{\lambda}{2}\Vert\theta\Vert^2,\qquad \lambda>0
```

- Larger $`\lambda`$: stronger weight penalty.
- Smaller $`\lambda`$: greater relative emphasis on data fit.
- The offset is not penalized in the MIT objective.

## 8. Objective Function 

```math
\boxed{J(\theta,\theta_0)=\frac1n\sum_{i=1}^n\max(0,1-y_i(\theta^Tx_i+\theta_0))+\frac{\lambda}{2}\Vert\theta\Vert^2}
```

```math
(\theta^*,\theta_0^*)=\mathrm{argmin}_{\theta,\theta_0}J(\theta,\theta_0)
```

**Objective = Average hinge loss + Regularization.** Balance training fit against the weight penalty to encourage a large margin.

## 9. Gradient Descent and SGD 

```math
\theta\leftarrow\theta-\eta\nabla_\theta J
```

$`\eta`$ is the learning rate. Use a subgradient at nondifferentiable points.

| Method | Data per update |
|---|---|
| Batch gradient descent | Entire training set |
| Stochastic gradient descent (SGD) | One randomly sampled example |
| Mini-batch SGD | A small batch |

For the unregularized perceptron or hinge loss, when its update condition holds:

```math
\theta\leftarrow\theta+\eta yx,\qquad \theta_0\leftarrow\theta_0+\eta y
```

The regularized objective additionally contributes the weight gradient $`\lambda\theta`$ (derived).

## 10. Essential Formulas

| Concept | Formula |
|---|---|
| Decision score | $`f(x)=\theta^Tx+\theta_0`$ |
| Functional margin | $`z=yf(x)`$ |
| Perceptron update | $`\theta\leftarrow\theta+yx`$ |
| Offset update | $`\theta_0\leftarrow\theta_0+y`$ |
| Point-to-boundary distance | $`\frac{\lvert f(x)\rvert}{\Vert\theta\Vert}`$ |
| Total margin width | $`2/\Vert\theta\Vert`$ |
| Perceptron loss (MIT) | $`\max(1,1-z)`$ |
| Hinge loss | $`\max(0,1-z)`$ |
| L2 penalty | $`\lambda\Vert\theta\Vert^2/2`$ |
| Gradient update | $`\theta\leftarrow\theta-\eta\nabla J`$ |

## 11. Knowledge Architecture

Linear classifier → Perceptron → Geometric margin → Hinge loss → Regularization → Objective function → Gradient descent / SGD.

**Core idea:** Move from correct classification to robust classification, then optimize the trade-off between data fit and margin.

## 12. Active Recall

1. Why is $`\theta`$ normal to the decision boundary? Boundary-point differences are orthogonal to $`\theta`$.
2. When does the perceptron update? When $`z\leq0`$.
3. Can an update harm other examples? Yes.
4. What is point-to-boundary distance? $`\lvert f(x)\rvert/\Vert\theta\Vert`$.
5. What is total margin width? $`2/\Vert\theta\Vert`$.
6. Why penalize the weight norm? To encourage wider margins while balancing loss.
7. Why use hinge loss? To penalize mistakes and insufficient functional margins.
8. Where are the loss kinks? Perceptron: $`z=0`$; hinge: $`z=1`$.
9. What is the objective? Average hinge loss plus regularization.
10. How does SGD differ from batch descent? It estimates the gradient using a randomly sampled example instead of the entire dataset.
