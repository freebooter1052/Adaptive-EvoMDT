"""A9 calibration (offline): a small logistic model for P(acceptable), and threshold selection (RAT).

Logistic or beta calibration only: isotonic regression overfits on a few hundred points (blueprint A9).
Threshold choice follows Learn-then-Test: a small pre-specified grid, Clopper-Pearson upper bounds, and
fixed-sequence testing along the grid. Any guarantee covers the judge's proxy label under exchangeability.
It is not a guarantee about clinical harm. Fit on the calibration split only, then freeze.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.stats import beta as beta_dist

FEATURES = ("lowest_confidence", "confidence_spread", "agreement")


@dataclass
class Calibrator:
    coef: list[float]
    intercept: float
    features: tuple[str, ...] = FEATURES
    mean: list[float] = field(default_factory=list)
    scale: list[float] = field(default_factory=list)
    method: str = "logistic"
    fitted_on: dict = field(default_factory=dict)

    def predict(self, signals: dict[str, float]) -> float:
        x = np.array([signals[name] for name in self.features], dtype=float)
        if self.mean:
            x = (x - np.array(self.mean)) / np.array(self.scale)
        z = float(np.dot(self.coef, x) + self.intercept)
        return round(1.0 / (1.0 + math.exp(-z)), 4)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.__dict__, indent=1, default=list), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Calibrator":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        raw["features"] = tuple(raw["features"])
        return cls(**raw)


def fit_logistic(X: np.ndarray, y: np.ndarray, *, l2: float = 1.0, iterations: int = 100) -> tuple[np.ndarray, float]:
    """L2-penalized logistic regression by Newton-Raphson (no extra dependency). Intercept is not penalized."""
    n, d = X.shape
    A = np.hstack([X, np.ones((n, 1))])
    w = np.zeros(d + 1)
    penalty = np.eye(d + 1) * l2
    penalty[-1, -1] = 0.0
    for _ in range(iterations):
        p = 1.0 / (1.0 + np.exp(-A @ w))
        gradient = A.T @ (p - y) + penalty @ w
        hessian = (A.T * (p * (1 - p))) @ A + penalty
        step = np.linalg.solve(hessian, gradient)
        w -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return w[:-1], float(w[-1])


def fit_calibrator(rows: list[dict[str, float]], labels: list[int], *, l2: float = 1.0, fitted_on: dict | None = None) -> Calibrator:
    X = np.array([[row[name] for name in FEATURES] for row in rows], dtype=float)
    y = np.array(labels, dtype=float)
    mean, scale = X.mean(axis=0), X.std(axis=0)
    scale[scale == 0] = 1.0
    coef, intercept = fit_logistic((X - mean) / scale, y, l2=l2)
    return Calibrator(coef=coef.tolist(), intercept=intercept, mean=mean.tolist(), scale=scale.tolist(), fitted_on=fitted_on or {"n": len(rows)})


def beta_calibrate(scores: np.ndarray, labels: np.ndarray, *, l2: float = 1.0) -> Calibrator:
    """Beta calibration of a single score: logistic on [ln s, -ln(1-s)] (Kull et al., 2017)."""
    s = np.clip(scores, 1e-6, 1 - 1e-6)
    X = np.column_stack([np.log(s), -np.log(1 - s)])
    coef, intercept = fit_logistic(X, labels.astype(float), l2=l2)
    return Calibrator(coef=coef.tolist(), intercept=intercept, features=("ln_s", "neg_ln_1_minus_s"), method="beta")


def clopper_pearson_upper(k: int, n: int, alpha: float = 0.05) -> float:
    """One-sided (1 - alpha) upper bound on a binomial rate with k events in n trials."""
    if n == 0:
        return 1.0
    if k >= n:
        return 1.0
    return float(beta_dist.ppf(1 - alpha, k + 1, n - k))


def select_threshold(scores: list[float], bad: list[int], grid: list[float], *, risk_target: float, alpha: float = 0.05) -> dict:
    """Fixed-sequence Learn-then-Test along a grid ordered from strictest to most permissive.

    Each step tests H0: selective risk > risk_target at that threshold. Testing stops at the first threshold
    whose Clopper-Pearson upper bound exceeds the target; the last accepted one maximizes release share.
    Returns ``threshold: None`` when no grid point is certified, which is a valid and reportable result.
    """
    s, b = np.array(scores), np.array(bad)
    accepted = None
    path = []
    for threshold in sorted(grid, reverse=True):
        released = s >= threshold
        n, k = int(released.sum()), int(b[released].sum())
        upper = clopper_pearson_upper(k, n, alpha)
        path.append({"threshold": threshold, "released": n, "bad": k, "empirical_risk": round(k / n, 4) if n else None, "upper": round(upper, 4)})
        if n == 0:
            continue
        if upper > risk_target:
            break
        accepted = threshold
    return {"threshold": accepted, "risk_target": risk_target, "alpha": alpha, "path": path}


def expected_calibration_error(probabilities: list[float], labels: list[int], bins: int = 10) -> float:
    p, y = np.array(probabilities), np.array(labels)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (p >= low) & (p < high if high < 1 else p <= high)
        if mask.any():
            ece += mask.mean() * abs(p[mask].mean() - y[mask].mean())
    return round(float(ece), 4)
