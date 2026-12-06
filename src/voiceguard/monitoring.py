"""Continuous statistical audit monitor: Wald SPRT & Population Stability Index (PSI)."""

from __future__ import annotations

import math

import numpy as np

from .models import MonitoringConfig


class SPRTBreachMonitor:
    """Sequential Probability Ratio Test for continuous compliance breach-rate auditing."""

    def __init__(self, config: MonitoringConfig) -> None:
        p0 = config.sprt_p0_baseline
        p1 = config.sprt_p1_breach
        alpha = config.sprt_alpha
        beta = config.sprt_beta

        self._upper_bound = math.log((1.0 - beta) / alpha)
        self._lower_bound = math.log(beta / (1.0 - alpha))
        self._llr_breach = math.log(p1 / p0)
        self._llr_clean = math.log((1.0 - p1) / (1.0 - p0))

        self.llr: float = 0.0
        self.total_calls: int = 0
        self.breach_calls: int = 0
        self.decision: str = "CONTINUE"
        self.llr_history: list[float] = [0.0]

    def update(self, call_breached: bool) -> str:
        self.total_calls += 1
        if call_breached:
            self.breach_calls += 1
            self.llr += self._llr_breach
        else:
            self.llr += self._llr_clean

        self.llr_history.append(round(self.llr, 4))
        if len(self.llr_history) > 80:
            self.llr_history.pop(0)

        if self.llr >= self._upper_bound:
            self.decision = "REJECT_H0_ALERT"
        elif self.llr <= self._lower_bound:
            self.decision = "ACCEPT_H0_COMPLIANT"
        else:
            self.decision = "CONTINUE"
        return self.decision

    @property
    def upper_bound(self) -> float:
        return round(self._upper_bound, 4)

    @property
    def lower_bound(self) -> float:
        return round(self._lower_bound, 4)

    @property
    def alert_triggered(self) -> bool:
        return self.decision == "REJECT_H0_ALERT"


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index between baseline and production risk scores."""
    if len(expected) == 0 or len(actual) == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, bins + 1)
    exp_hist, _ = np.histogram(expected, bins=edges)
    act_hist, _ = np.histogram(actual, bins=edges)
    exp_pct = np.clip(exp_hist / max(len(expected), 1), 1e-6, 1.0)
    act_pct = np.clip(act_hist / max(len(actual), 1), 1e-6, 1.0)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
