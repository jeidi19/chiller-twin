"""Train the anomaly detector and set its alarm threshold.

    python -m ml.train                                           (the model of ml/model.py)
    python -m ml.train --baseline --max-false-alarms-per-day 1   (the baseline, to compare)

Three sets of runs, three jobs:

1. the model is fitted on the windows of the **training** runs, which are all normal: it
   learns what normal looks like and never sees a fault;
2. the threshold is set on the normal windows of the **validation** runs, which the model
   has not seen: scores on the data a model was fitted on are too optimistic. The
   threshold is the most sensitive one that keeps the false alarms within the budget of
   ``MAX_FALSE_ALARMS_PER_DAY``. The faults of the validation runs are not used to set it;
3. the **test** runs are not touched here: see ``ml/evaluate.py``.

The result is one file (a ``Detector``, see ``ml/detector.py``) and a report on the
validation runs.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

from ml import detector as detector_io
from ml import features, model
from ml.baseline import RobustBands
from ml.detector import Detector, anomaly_score
from ml.evaluate import DEFAULT_MODEL, SECONDS_PER_DAY, alarm_events, evaluate, to_markdown
from ml.windows import feature_table
from simulator.faults import NORMAL_LABEL


def choose_threshold(
    score: np.ndarray, run_id: np.ndarray, step_s: float, max_false_alarms_per_day: float
) -> float:
    """The most sensitive threshold within the budget, from the scores of normal windows.

    A window is in alarm when its score is above the threshold. Starting from the highest
    score (no alarm at all) the threshold is lowered one score at a time and stops before
    the false alarms per day exceed the budget, so the chosen threshold and every higher one
    are within it. Lowering it further could, by chance, merge two alarms into one and fit
    the budget again: that is not a threshold to trust.
    """
    if len(score) == 0:
        raise ValueError("No normal windows to set the threshold on")
    if not np.isfinite(score).all():
        raise ValueError("The model gave scores that are not finite")
    if max_false_alarms_per_day < 0:
        raise ValueError("The false alarm budget cannot be negative")
    days = len(score) * step_s / SECONDS_PER_DAY
    candidates = np.unique(score)[::-1]
    chosen = candidates[0]
    for threshold in candidates:
        if alarm_events(score > threshold, run_id) / days > max_false_alarms_per_day:
            break
        chosen = threshold
    return float(chosen)


def train(dataset_dir: Path, unfitted: Any, max_false_alarms_per_day: float) -> Detector:
    training = feature_table(dataset_dir, ["train"])
    if len(training.x) == 0:
        raise ValueError(f"No training windows in {dataset_dir}")
    if not (training.label == NORMAL_LABEL).all():
        raise ValueError("The training runs must be normal: the model learns normal only")
    fitted = unfitted
    fitted.fit(training.x)

    validation = feature_table(dataset_dir, ["val"])
    normal = validation.label == NORMAL_LABEL
    threshold = choose_threshold(
        anomaly_score(fitted, validation.x[normal]),
        validation.run_id[normal],
        features.STEP_S,
        max_false_alarms_per_day,
    )
    return Detector(
        model=fitted,
        threshold=threshold,
        feature_names=training.names,
        window_s=features.WINDOW_S,
        step_s=features.STEP_S,
        warmup_s=features.WARMUP_S,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ml.train", description=__doc__.split("\n")[0])
    parser.add_argument("--data", default="data/dataset", type=Path)
    parser.add_argument("--out", default=DEFAULT_MODEL, type=Path)
    parser.add_argument(
        "--baseline", action="store_true", help="one band per feature, see ml/baseline.py"
    )
    parser.add_argument(
        "--max-false-alarms-per-day",
        type=float,
        default=None,
        help="alarm budget; default: MAX_FALSE_ALARMS_PER_DAY of ml/model.py",
    )
    args = parser.parse_args(argv)

    budget = args.max_false_alarms_per_day
    if budget is None:
        budget = model.MAX_FALSE_ALARMS_PER_DAY
    if budget is None:
        print(
            "error: choose MAX_FALSE_ALARMS_PER_DAY in ml/model.py "
            "or pass --max-false-alarms-per-day",
            file=sys.stderr,
        )
        return 1
    try:
        unfitted = RobustBands() if args.baseline else model.build_model()
    except NotImplementedError as exc:
        print(f"error: {exc} Use --baseline meanwhile.", file=sys.stderr)
        return 1

    detector = train(args.data, unfitted, budget)
    detector_io.save(detector, args.out)
    print(f"{type(detector.model).__name__} saved to {args.out}")
    print(
        f"Alarm above an anomaly score of {detector.threshold:.4g} "
        f"(budget: {budget:g} false alarms per day).\n"
    )
    print(to_markdown(evaluate(detector, args.data, "val")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
