"""
Probability & Statistical Inference: Two-Sample Hypothesis Test & Monte Carlo Simulation
Author: Awura Ama Safo
"""

import numpy as np
import matplotlib.pyplot as plt


def run_statistical_inference(seed: int = 42) -> None:
    rng = np.random.default_rng(seed)

    # Simulate baseline vs. intervention environmental readings (n = 60 each)
    baseline = rng.normal(loc=54.0, scale=8.5, size=60)
    intervention = rng.normal(loc=47.2, scale=7.8, size=60)

    # Two-sample Welch t-statistic and 95% confidence interval for difference in means
    diff_mean = baseline.mean() - intervention.mean()
    se_diff = np.sqrt(baseline.var(ddof=1) / len(baseline) + intervention.var(ddof=1) / len(intervention))
    t_stat = diff_mean / se_diff
    ci_low, ci_high = diff_mean - 1.96 * se_diff, diff_mean + 1.96 * se_diff

    print(f"Mean Reduction: {diff_mean:.2f} units (95% CI: [{ci_low:.2f}, {ci_high:.2f}])")
    print(f"Welch t-statistic: {t_stat:.3f}")

    # Monte Carlo simulation (20,000 draws) of threshold exceedance P(X > 50)
    mc_baseline = rng.normal(baseline.mean(), baseline.std(ddof=1), size=20_000)
    mc_intervention = rng.normal(intervention.mean(), intervention.std(ddof=1), size=20_000)

    p_exceed_base = np.mean(mc_baseline > 50.0)
    p_exceed_int = np.mean(mc_intervention > 50.0)
    print(f"Monte Carlo P(X > 50) — Baseline: {p_exceed_base:.1%}, Intervention: {p_exceed_int:.1%}")

    plt.figure(figsize=(7, 4.2))
    plt.hist(mc_baseline, bins=45, alpha=0.6, density=True, label="Baseline Distribution")
    plt.hist(mc_intervention, bins=45, alpha=0.6, density=True, label="Intervention Distribution")
    plt.axvline(50.0, color="#dc2626", linestyle="--", linewidth=1.8, label="Safety Threshold (50.0)")
    plt.xlabel("Measured Indicator Value")
    plt.ylabel("Probability Density")
    plt.title("Monte Carlo Uncertainty & Threshold Exceedance Analysis")
    plt.legend()
    plt.tight_layout()
    plt.savefig("monte_carlo_inference.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    run_statistical_inference()
