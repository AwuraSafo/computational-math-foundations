"""
Linear Algebra: Covariance Eigen-Decomposition, SVD & Principal Component Analysis (PCA)
Author: Awura Ama Safo
"""

import numpy as np
import matplotlib.pyplot as plt


def run_pca_from_scratch(seed: int = 42) -> None:
    rng = np.random.default_rng(seed)

    # Simulate 200 observations across 4 correlated environmental indicators
    latent_factor = rng.normal(0, 1, 200)
    data = np.column_stack([
        2.5 * latent_factor + rng.normal(0, 0.4, 200),
        1.8 * latent_factor + rng.normal(0, 0.5, 200),
        -1.2 * latent_factor + rng.normal(0, 0.6, 200),
        rng.normal(0, 1.0, 200),
    ])

    # Standardize features (zero mean, unit variance)
    standardized = (data - data.mean(axis=0)) / data.std(axis=0, ddof=1)

    # Compute sample covariance matrix: Sigma = (1 / (n - 1)) * X^T X
    cov_matrix = (standardized.T @ standardized) / (standardized.shape[0] - 1)

    # Symmetric eigen-decomposition & Singular Value Decomposition (SVD)
    eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    _, singular_values, _ = np.linalg.svd(standardized, full_matrices=False)

    # Verify orthogonality: V^T V = I
    orthogonality_error = np.max(np.abs(eigenvectors.T @ eigenvectors - np.eye(4)))
    explained_variance_ratio = eigenvalues / eigenvalues.sum()

    print("Eigenvalues:", np.round(eigenvalues, 4))
    print("Singular Values:", np.round(singular_values, 4))
    print("Explained Variance Ratio:", np.round(explained_variance_ratio, 4))
    print(f"Max Orthogonality Error ||V^T V - I||: {orthogonality_error:.2e}")

    # Plot scree & cumulative explained variance
    components = np.arange(1, len(eigenvalues) + 1)
    plt.figure(figsize=(7, 4.2))
    plt.bar(components, explained_variance_ratio * 100, alpha=0.8, label="Individual (%)")
    plt.plot(
        components,
        np.cumsum(explained_variance_ratio) * 100,
        marker="o",
        color="#d97706",
        linewidth=2,
        label="Cumulative (%)",
    )
    plt.xticks(components, [f"PC{i}" for i in components])
    plt.ylabel("Variance Explained (%)")
    plt.title("Eigenvalue Decomposition & SVD: PCA Explained Variance")
    plt.legend()
    plt.tight_layout()
    plt.savefig("pca_explained_variance.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    run_pca_from_scratch()
