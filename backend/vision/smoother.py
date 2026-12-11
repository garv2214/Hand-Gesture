"""
One-Euro Coordinate Smoothing & Ergonomic Active Touchpad Zone Mapper.

Reference:
Casiez, G., Roussel, N., & Vogel, D. (2012).
"1€ Filter: A Simple Speed-based Low-pass Filter for Noisy Input in Interactive Systems."
CHI '12.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple


def _smoothing_factor(te: float, cutoff: float) -> float:
    """Computes exponential smoothing alpha from sample period te and cutoff frequency (Hz)."""
    tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-5))
    return 1.0 / (1.0 + tau / max(te, 1e-5))


class OneEuroFilter1D:
    """
    Real-time 1D One-Euro Filter.
    Eliminates micro-jitter during slow precision strokes via `min_cutoff` while
    dynamically raising the cutoff frequency via `beta * |dx/dt|` during fast strokes
    for near-zero perceptual lag.
    """

    def __init__(
        self,
        min_cutoff: float = 1.2,
        beta: float = 6.0,
        d_cutoff: float = 1.0,
    ) -> None:
        self.min_cutoff: float = float(min_cutoff)
        self.beta: float = float(beta)
        self.d_cutoff: float = float(d_cutoff)

        self._x_prev: float | None = None
        self._dx_prev: float = 0.0
        self._t_prev: float | None = None

    def reset(self) -> None:
        """Clears filter history when hand tracking is lost or restarted."""
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None

    def configure(
        self,
        min_cutoff: float | None = None,
        beta: float | None = None,
        d_cutoff: float | None = None,
    ) -> None:
        """Updates filter hyperparameters dynamically at runtime."""
        if min_cutoff is not None and min_cutoff > 0.0:
            self.min_cutoff = float(min_cutoff)
        if beta is not None and beta >= 0.0:
            self.beta = float(beta)
        if d_cutoff is not None and d_cutoff > 0.0:
            self.d_cutoff = float(d_cutoff)

    def filter(self, value: float, timestamp: float) -> float:
        """Filters a single scalar coordinate sample at `timestamp` (seconds)."""
        if self._t_prev is None or self._x_prev is None:
            self._x_prev = float(value)
            self._dx_prev = 0.0
            self._t_prev = float(timestamp)
            return self._x_prev

        te = float(timestamp) - self._t_prev
        # Guard against non-monotonic timestamps or large tracking dropouts (> 400ms)
        if te <= 1e-6:
            te = 1.0 / 60.0
        elif te > 0.40:
            self._x_prev = float(value)
            self._dx_prev = 0.0
            self._t_prev = float(timestamp)
            return self._x_prev

        # 1. Estimate and low-pass filter the first derivative (speed)
        a_d = _smoothing_factor(te, self.d_cutoff)
        dx = (float(value) - self._x_prev) / te
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev

        # 2. Adapt cutoff frequency linearly with filtered speed
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = _smoothing_factor(te, cutoff)
        x_hat = a * float(value) + (1.0 - a) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = float(timestamp)
        return x_hat


class OneEuroPoint2D:
    """
    Paired 2D One-Euro Filter specifically tuned for LM_08 index fingertip tracking.
    Defaults assume normalized [0..1] canvas coordinates (typical stroke speeds 0.1-3.0 units/s).
    """

    def __init__(
        self,
        min_cutoff: float = 1.2,
        beta: float = 6.0,
        d_cutoff: float = 1.0,
    ) -> None:
        self._fx = OneEuroFilter1D(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)
        self._fy = OneEuroFilter1D(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)

    def reset(self) -> None:
        self._fx.reset()
        self._fy.reset()

    def configure(
        self,
        min_cutoff: float | None = None,
        beta: float | None = None,
        d_cutoff: float | None = None,
    ) -> None:
        self._fx.configure(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)
        self._fy.configure(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)

    def filter(self, x: float, y: float, timestamp: float) -> Tuple[float, float]:
        """Returns smoothed (x, y) cursor coordinates."""
        return (
            self._fx.filter(x, timestamp),
            self._fy.filter(y, timestamp),
        )


@dataclass
class TouchpadZoneMapper:
    """
    Ergonomic Active Touchpad Zone Mapper.
    Maps an inner bounding box `[margin_inset, 1.0 - margin_inset]` in camera space
    onto `[0.0, 1.0]` of the interactive drawing canvas so users can reach all four
    corners comfortably without overextending their arm.
    """

    margin_inset: float = 0.15

    def set_margin(self, margin: float) -> None:
        """Sets inset margin ratio, clamped safely to [0.0, 0.38]."""
        self.margin_inset = max(0.0, min(0.38, float(margin)))

    def map_point(self, norm_x: float, norm_y: float) -> Tuple[float, float]:
        """Projects normalized camera coordinates [0..1] into full [0..1] canvas space."""
        m = self.margin_inset
        span = max(1e-4, 1.0 - 2.0 * m)
        mapped_x = max(0.0, min(1.0, (float(norm_x) - m) / span))
        mapped_y = max(0.0, min(1.0, (float(norm_y) - m) / span))
        return mapped_x, mapped_y
