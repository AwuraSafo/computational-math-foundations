"""
Multivariable Calculus: Partial Derivatives, Gradient Descent & Hessian Verification
Author: Awura Ama Safo
"""

import numpy as np
import matplotlib.pyplot as plt


def objective(x: float, y: float) -> float:
    """Convex quadratic cost surface with coupling term."""
    return 3.0 * (x - 2.0) ** 2 + 2.0 * (y + 1.5) ** 2 + 1.5 * (x - 2.0) * (y + 1.5) + 4.0


def gradient(x: float, y: float) -> np.ndarray:
    """Analytical partial derivatives [df/dx, df/dy]."""
    df_dx = 6.0 * (x - 2.0) + 1.5 * (y + 1.5)
    df_dy = 4.0 * (y + 1.5) + 1.5 * (x - 2.0)
    return np.array([df_dx, df_dy])


def run_gradient_descent(learning_rate: float = 0.08, steps: int = 60) -> None:
    # Verify Hessian matrix at stationary point is positive definite
    hessian = np.array([[6.0, 1.5], [1.5, 4.0]])
    hessian_eigs = np.linalg.eigvalsh(hessian)
    print("Hessian Eigenvalues (all > 0 confirms strict local minimum):", hessian_eigs)

    point = np.array([-3.5, 3.0])
    trajectory = [point.copy()]

    for _ in range(steps):
        grad = gradient(point[0], point[1])
        point = point - learning_rate * grad
        trajectory.append(point.copy())

    trajectory = np.array(trajectory)
    print(f"Converged Minimum: (x*, y*) = ({point[0]:.4f}, {point[1]:.4f}), f(x*, y*) = {objective(point[0], point[1]):.4f}")

    # Contour plot of optimization path
    grid_x = np.linspace(-4.5, 4.5, 200)
    grid_y = np.linspace(-4.0, 4.0, 200)
    X, Y = np.meshgrid(grid_x, grid_y)
    Z = objective(X, Y)

    plt.figure(figsize=(7, 4.8))
    contours = plt.contour(X, Y, Z, levels=20, cmap="viridis")
    plt.clabel(contours, inline=True, fontsize=8)
    plt.plot(trajectory[:, 0], trajectory[:, 1], "o-", color="#dc2626", markersize=4, label="Gradient Descent Path")
    plt.scatter([2.0], [-1.5], color="#111827", zorder=5, label="Analytical Minimum (2.0, -1.5)")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Multivariable Optimization: Gradient Descent Trajectory")
    plt.legend()
    plt.tight_layout()
    plt.savefig("gradient_descent_trajectory.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    run_gradient_descent()
