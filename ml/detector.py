"""A trained detector: the fitted model together with everything needed to use it.

Training and the live scorer must agree on more than the model: which features, in which
order, computed on windows of which length, and above which score an alarm is raised. A
``Detector`` carries all of it in one file, so the scorer cannot pair a model with the
wrong features or the wrong threshold.

The file is written with joblib, which is pickle underneath: loading one runs code, so only
load files produced by ``ml.train`` on this machine.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from ml import features


@dataclass(frozen=True)
class Detector:
    model: Any  # fitted, with score_samples()
    threshold: float  # a window is in alarm when its anomaly score is above this
    feature_names: tuple[str, ...]
    window_s: float
    step_s: float
    warmup_s: float

    def anomaly_score(self, x: np.ndarray) -> np.ndarray:
        """One number per window: the higher, the more anomalous."""
        return anomaly_score(self.model, x)

    def alarms(self, x: np.ndarray) -> np.ndarray:
        return self.anomaly_score(x) > self.threshold

    def check_features(self, names: tuple[str, ...]) -> None:
        """Refuse to score features other than the ones the model was trained on."""
        current = (features.WINDOW_S, features.STEP_S, features.WARMUP_S)
        if tuple(names) != self.feature_names or current != (
            self.window_s,
            self.step_s,
            self.warmup_s,
        ):
            raise ValueError(
                "The detector was trained on different features or windows than those of "
                "ml/features.py now: train it again with `python -m ml.train`"
            )


def anomaly_score(model: Any, x: np.ndarray) -> np.ndarray:
    """Flip the scikit-learn convention (lower = more anomalous) into higher = more anomalous."""
    return -np.asarray(model.score_samples(x), dtype=float)


def save(detector: Detector, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(detector, path)


def load(path: Path) -> Detector:
    detector = joblib.load(path)
    if not isinstance(detector, Detector):
        raise ValueError(f"{path} does not hold a detector saved by ml.train")
    return detector
