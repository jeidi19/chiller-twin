"""Baseline anomaly detector: one band per feature.

The simplest detector that makes sense on physical features, and the one any learned model
has to beat. It learns, from normal windows only, where each feature usually sits and how
much it usually spreads; a window is then as anomalous as its worst feature, measured in
"usual spreads" away from normal:

    distance of feature j = |x_j - median_j| / spread_j
    anomaly              = the largest distance over the features

It is what an alarm on a controller does with fixed limits, except that the limits come
from data. Median and MAD (median absolute deviation, scaled to match a standard deviation
on gaussian data) are used instead of mean and standard deviation so that a few unusual
normal windows, such as the hour after a setpoint change, do not widen the bands.

Two properties matter here:

- the farther a window is from normal, the higher its score, with no upper limit: a value
  never seen in training is not "as anomalous as the edge of normal", it is more;
- a feature that never changes in normal operation still counts. Its spread would be
  zero, so ``min_scale_fraction`` sets a floor relative to its usual value (0.5 %: 10 W on
  the 2000 W of the compressor).

Limit: each feature is judged on its own, so an anomaly that only shows in the combination
of two features, each inside its own band, is not seen.
"""

from __future__ import annotations

import numpy as np

MAD_TO_STD = 1.4826  # MAD * this = standard deviation, on gaussian data


class RobustBands:
    """Same interface as scikit-learn detectors: ``fit`` and ``score_samples``."""

    def __init__(self, min_scale_fraction: float = 0.005):
        self.min_scale_fraction = min_scale_fraction

    def fit(self, x: np.ndarray) -> RobustBands:
        x = np.asarray(x, dtype=float)
        self.center_ = np.median(x, axis=0)
        spread = MAD_TO_STD * np.median(np.abs(x - self.center_), axis=0)
        floor = np.maximum(self.min_scale_fraction * np.abs(self.center_), 1e-9)
        self.scale_ = np.maximum(spread, floor)
        return self

    def distances(self, x: np.ndarray) -> np.ndarray:
        """Per feature, how many usual spreads each window is away from normal."""
        return np.abs((np.asarray(x, dtype=float) - self.center_) / self.scale_)

    def score_samples(self, x: np.ndarray) -> np.ndarray:
        """As in scikit-learn: the lower, the more anomalous."""
        return -self.distances(x).max(axis=1)
