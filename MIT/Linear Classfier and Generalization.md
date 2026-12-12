# MIT Machine Learning — Memory Notes

**Topics:** Perceptron, margins, loss functions, regularization, and optimization  
**Source:** MIT ML - Google Docs.pdf (11 pages)

## 1. Linear Classifier

$$f(x)=\theta^Tx+\theta_0,\qquad h(x)=\operatorname{sign}(f(x))$$

- $x$: feature vector; $y\in\{-1,+1\}$: true label.
- $\theta$: weight vector, normal to the decision boundary.
- $\theta_0$: offset (bias), controlling boundary position for fixed $\theta$.
- Decision boundary: $\theta^Tx+\theta_0=0$. It passes through the origin if $\theta_0=0$ and $\theta\ne0$.

## 2. Perceptron Algorithm (pp. 1–2)

**Functional margin (leeway):**

$$z=y(\theta^Tx+\theta_0)$$

| Condition | Meaning |
|---|---|
| $z>0$ | Correct classification |
| $z=0$ | On the decision boundary |
| $z<0$ | Incorrect classification |

Initialize parameters to zero. For each training example, update if $z\leq0$:

- Without offset: $\theta\leftarrow\theta+yx$.
- With offset: $\theta\leftarrow\theta+yx$, $\theta_0\leftarrow\theta_0+y$.

**Key property (derived):** With offset, the updated example's margin becomes

$$z_{new}=z_{old}+\|x\|^2+1.$$

Its training error can decrease or remain unchanged, but cannot increase. Other examples may become misclassified.

## 3. Dot Product and Projection (pp. 3–4)

$$a^Tb=\sum_j a_jb_j=\|a\|\|b\|\cos\phi$$

Scalar projection of $b$ onto the direction of $a\ne0$:

$$\operatorname{comp}_a(b)=\frac{a^Tb}{\|a\|}$$

Example: $a=(4,0)$, $b=(3,4)$. Dot product = 12; scalar projection = 3.

## 4. Point-to-Hyperplane Distance (p. 3)

For $\theta\ne0$, the perpendicular distance from a point $x$ to the decision boundary is

$$\boxed{d(x)=\frac{|\theta^Tx+\theta_0|}{\|\theta\|}}$$

The label-signed geometric margin is $z/\|\theta\|$ (derived). Unlike the functional margin, it is invariant to positive rescaling of both parameters.

## 5. Large Margin Classification (pp. 4–9)

| Boundary | Equation |
|---|---|
| Positive margin | $f(x)=1$ |
| Decision boundary | $f(x)=0$ |
| Negative margin | $f(x)=-1$ |

$$\boxed{\text{Single margin}=\frac{1}{\|\theta\|},\qquad \text{Total width}=\frac{2}{\|\theta\|}}$$

- All three boundaries share the same normal vector and are parallel.
- Smaller weight norm means wider margin boundaries, provided classification requirements are considered.
- Large margins improve robustness to small input perturbations.
- Maximizing $1/\|\theta\|$ is equivalent to minimizing $\frac12\|\theta\|^2$ under the same feasible constraints and $\theta\ne0$.

## 6. Loss Functions (pp. 9–10)

| Property | Perceptron loss (MIT) | Hinge loss |
|---|---|---|
| Formula | $\max(1,1-z)$ | $\max(0,1-z)$ |
| Minimum | 1 | 0 |
| Update condition | $z\leq0$ | $z<1$ |
| Nondifferentiable point | $z=0$ | $z=1$ |
| Loss-only update | $\eta yx$ | $\eta yx$ |

MIT's perceptron loss differs from the conventional $\max(0,-z)$ by a constant of 1; their minimizers are identical.

Hinge loss penalizes both misclassification and correct classification with insufficient functional margin. At the kink, the subgradient with respect to $z$ can be any value in $[-1,0]$. The update conventions above choose an update at the perceptron kink and no update at the hinge kink.

## 7. Regularization (p. 9)

L2 regularization penalizes large weights:

$$R(\theta)=\frac{\lambda}{2}\|\theta\|^2,\qquad \lambda>0$$

- Larger $\lambda$: stronger weight penalty.
- Smaller $\lambda$: greater relative emphasis on data fit.
- The offset is not penalized in the MIT objective.

## 8. Objective Function (p. 9)

$$\boxed{J(\theta,\theta_0)=\frac1n\sum_{i=1}^n\max(0,1-y_i(\theta^Tx_i+\theta_0))+\frac{\lambda}{2}\|\theta\|^2}$$

$$ (\theta^*,\theta_0^*)=\arg\min_{\theta,\theta_0}J(\theta,\theta_0) $$

**Objective = Average hinge loss + Regularization.** Balance training fit against the weight penalty to encourage a large margin.

## 9. Gradient Descent and SGD (pp. 10–11)

$$\theta\leftarrow\theta-\eta\nabla_\theta J$$

$\eta$ is the learning rate. Use a subgradient at nondifferentiable points.

| Method | Data per update |
|---|---|
| Batch gradient descent | Entire training set |
| Stochastic gradient descent (SGD) | One randomly sampled example |
| Mini-batch SGD | A small batch |

For the unregularized perceptron or hinge loss, when its update condition holds:

$$\theta\leftarrow\theta+\eta yx,\qquad \theta_0\leftarrow\theta_0+\eta y$$

The regularized objective additionally contributes the weight gradient $\lambda\theta$ (derived).

## 10. Essential Formulas

| Concept | Formula |
|---|---|
| Decision score | $f(x)=\theta^Tx+\theta_0$ |
| Functional margin | $z=yf(x)$ |
| Perceptron update | $\theta\leftarrow\theta+yx$ |
| Offset update | $\theta_0\leftarrow\theta_0+y$ |
| Point-to-boundary distance | $\frac{\lvert f(x)\rvert}{\|\theta\|}$ |
| Total margin width | $2/\|\theta\|$ |
| Perceptron loss (MIT) | $\max(1,1-z)$ |
| Hinge loss | $\max(0,1-z)$ |
| L2 penalty | $\lambda\|\theta\|^2/2$ |
| Gradient update | $\theta\leftarrow\theta-\eta\nabla J$ |

## 11. Knowledge Architecture

Linear classifier → Perceptron → Geometric margin → Hinge loss → Regularization → Objective function → Gradient descent / SGD.

**Core idea:** Move from correct classification to robust classification, then optimize the trade-off between data fit and margin.

## 12. Active Recall

1. Why is $\theta$ normal to the decision boundary? Boundary-point differences are orthogonal to $\theta$.
2. When does the perceptron update? When $z\leq0$.
3. Can an update harm other examples? Yes.
4. What is point-to-boundary distance? $|f(x)|/\|\theta\|$.
5. What is total margin width? $2/\|\theta\|$.
6. Why penalize the weight norm? To encourage wider margins while balancing loss.
7. Why use hinge loss? To penalize mistakes and insufficient functional margins.
8. Where are the loss kinks? Perceptron: $z=0$; hinge: $z=1$.
9. What is the objective? Average hinge loss plus regularization.
10. How does SGD differ from batch descent? It estimates the gradient using a randomly sampled example instead of the entire dataset.
