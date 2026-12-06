"""Confidence calibration (Temperature Scaling), ECE, and Risk-Coverage curves (RQ3)."""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
from scipy.optimize import minimize_scalar


def softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


class TemperatureScaler:
    """Post-hoc temperature scaling fitted on validation logits via NLL minimization."""

    def __init__(self, temperature: float = 1.0) -> None:
        self.temperature = float(temperature)

    def fit(
        self,
        logits_list: Sequence[np.ndarray],
        gold_indices: Sequence[int],
    ) -> float:
        """Find T > 0 minimizing negative log-likelihood on validation examples."""
        if not logits_list:
            self.temperature = 1.0
            return self.temperature

        def nll(temp: float) -> float:
            t = max(temp, 1e-3)
            total = 0.0
            for logits, gold in zip(logits_list, gold_indices):
                probs = softmax_np(np.asarray(logits, dtype=np.float64) / t)
                total -= float(np.log(np.clip(probs[gold], 1e-12, 1.0)))
            return total / len(logits_list)

        res = minimize_scalar(nll, bounds=(0.1, 10.0), method="bounded")
        self.temperature = float(res.x)
        return self.temperature

    def calibrate_probs(self, logits: np.ndarray) -> np.ndarray:
        return softmax_np(np.asarray(logits, dtype=np.float64) / max(self.temperature, 1e-3))


def expected_calibration_error(
    confidences: Sequence[float],
    correct_flags: Sequence[bool],
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) over equal-width bins in [0, 1]."""
    n = len(confidences)
    if n == 0:
        return 0.0
    confs = np.asarray(confidences, dtype=np.float64)
    accs = np.asarray([1.0 if c else 0.0 for c in correct_flags], dtype=np.float64)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (confs >= lo) & (confs <= hi)
        else:
            mask = (confs >= lo) & (confs < hi)
        count = int(np.sum(mask))
        if count == 0:
            continue
        bin_acc = float(np.mean(accs[mask]))
        bin_conf = float(np.mean(confs[mask]))
        ece += (count / n) * abs(bin_acc - bin_conf)
    return float(ece)


def compute_risk_coverage(
    confidences: Sequence[float],
    correct_flags: Sequence[bool],
    thresholds: Sequence[float] = (0.0, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95),
) -> List[Dict[str, float]]:
    """Evaluate selective risk (error rate among accepted predictions) vs coverage."""
    n = len(confidences)
    if n == 0:
        return []
    confs = np.asarray(confidences, dtype=np.float64)
    errs = np.asarray([0.0 if c else 1.0 for c in correct_flags], dtype=np.float64)

    curve: List[Dict[str, float]] = []
    for tau in thresholds:
        accepted = confs >= tau
        n_acc = int(np.sum(accepted))
        cov = n_acc / n
        risk = float(np.mean(errs[accepted])) if n_acc > 0 else 0.0
        curve.append(
            {
                "threshold": round(float(tau), 3),
                "coverage": round(cov, 4),
                "selective_risk": round(risk, 4),
                "n_accepted": n_acc,
            }
        )
    return curve
