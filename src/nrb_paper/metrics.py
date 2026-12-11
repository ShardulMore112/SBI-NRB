from __future__ import annotations

import numpy as np
from scipy import stats


def nrb(top_sbi: np.ndarray, bottom_sbi: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    return (top_sbi - bottom_sbi) / (top_sbi + bottom_sbi + eps)


def summary(values: np.ndarray, seed: int, replicates: int) -> dict[str, float]:
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    boot = rng.choice(values, (replicates, len(values)), replace=True).mean(axis=1)
    test = stats.ttest_1samp(values, 0.0)
    return {"n": len(values), "mean_nrb": float(values.mean()), "sd_nrb": float(values.std(ddof=1)), "ci_low": float(np.quantile(boot, .025)), "ci_high": float(np.quantile(boot, .975)), "t_stat": float(test.statistic), "p_value": float(test.pvalue), "cohens_d": float(values.mean() / (values.std(ddof=1) + 1e-8))}


def paired_stats(a: np.ndarray, b: np.ndarray, seed: int, replicates: int) -> dict[str, float]:
    delta = np.asarray(a) - np.asarray(b)
    rng, observed, hits = np.random.default_rng(seed), abs(float(delta.mean())), 0
    for _ in range(replicates):
        hits += abs(float((delta * rng.choice((-1.0, 1.0), len(delta))).mean())) >= observed
    test = stats.ttest_1samp(delta, 0.0)
    return {"mean_difference": float(delta.mean()), "paired_t_stat": float(test.statistic), "paired_t_p_value": float(test.pvalue), "permutation_p_value": float((hits + 1) / (replicates + 1)), "cohens_d": float(delta.mean() / (delta.std(ddof=1) + 1e-8))}
