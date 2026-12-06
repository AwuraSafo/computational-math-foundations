# Computational Math Foundations

Self-directed Python implementations of core mathematical concepts in **Linear Algebra**, **Multivariable Calculus**, and **Probability & Statistical Inference**, written from scratch with `NumPy` and `Matplotlib` to connect analytical derivations with numerical verification.

## Modules & Mathematical Formulations

### 1. Linear Algebra: Eigenvalue Decomposition, SVD & PCA (`01_linear_algebra_pca.py`)
- **Concepts:** Covariance matrix construction ($\Sigma = \frac{1}{n-1} X^\top X$), eigenvalue/eigenvector decomposition ($\Sigma \mathbf{v} = \lambda \mathbf{v}$), orthogonality verification ($V^\top V = I$), and Singular Value Decomposition ($X = U S V^\top$).
- **Application:** Projects correlated environmental indicator variables onto orthogonal principal components and plots individual and cumulative explained variance.

### 2. Multivariable Calculus: Gradients & Optimization (`02_multivariable_gradient_descent.py`)
- **Concepts:** Partial derivatives ($\frac{\partial f}{\partial x}, \frac{\partial f}{\partial y}$), gradient vectors ($\nabla f(x, y)$), Hessian positive-definiteness check for strict local minima, and iterative gradient descent ($\mathbf{x}_{k+1} = \mathbf{x}_k - \alpha \nabla f(\mathbf{x}_k)$).
- **Application:** Minimizes a two-variable resource-allocation cost surface and plots the convergence path across 2D contour levels.

### 3. Probability & Statistical Inference (`03_probability_monte_carlo.py`)
- **Concepts:** Sampling distributions, 95% confidence intervals, two-sample Welch's $t$-statistic, and Monte Carlo uncertainty propagation ($N = 20,000$ draws).
- **Application:** Evaluates statistical significance between baseline and intervention sensor readings and estimates threshold exceedance probabilities.

## Quick Start

```bash
git clone https://github.com/AwuraSafo/computational-math-foundations.git
cd computational-math-foundations
pip install numpy matplotlib
python 01_linear_algebra_pca.py
python 02_multivariable_gradient_descent.py
python 03_probability_monte_carlo.py
```
## Notes & Reflections

Coming from a combined undergraduate background in Political Science and Information Studies, I built this repository to bridge policy and systems analysis with hands-on mathematical modeling. Coding these algorithms from scratch, rather than relying solely on black-box library calls clarified how abstract derivations translate into real environmental and operational decisions. Seeing two orthogonal principal components capture 93.5% of multi-indicator variance, or watching a Monte Carlo simulation quantify how an intervention cuts threshold exceedance risk from 75.4% to 24.0%, reinforced how essential rigorous math is for clear, evidence-based technical work.


## Author

**Awura Ama Safo**
