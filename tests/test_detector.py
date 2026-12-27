"""A trained detector and its file (ml/detector.py)."""

import joblib
import numpy as np
import pytest

from ml import detector as detector_io
from ml import features
from ml.baseline import RobustBands
from ml.detector import Detector, anomaly_score

NAMES = ("a", "b")
X = np.random.default_rng(0).normal(0.0, 1.0, (200, 2))


def a_detector(**changes):
    values = dict(
        model=RobustBands().fit(X),
        threshold=3.0,
        feature_names=NAMES,
        window_s=features.WINDOW_S,
        step_s=features.STEP_S,
        warmup_s=features.WARMUP_S,
    )
    return Detector(**(values | changes))


def test_anomaly_score_is_higher_for_more_anomalous_windows():
    model = RobustBands().fit(X)
    points = np.array([[0.0, 0.0], [5.0, 0.0], [50.0, 0.0]])
    scores = anomaly_score(model, points)
    assert (np.diff(scores) > 0).all()
    assert np.array_equal(scores, -model.score_samples(points))


def test_a_window_is_in_alarm_above_the_threshold():
    detector = a_detector()
    alarms = detector.alarms(np.array([[0.0, 0.0], [2.0, 0.0], [5.0, 0.0]]))
    assert alarms.tolist() == [False, False, True]


def test_save_and_load_give_back_the_same_detector(tmp_path):
    path = tmp_path / "models" / "detector.joblib"  # the folder does not exist yet
    detector = a_detector()
    detector_io.save(detector, path)
    loaded = detector_io.load(path)
    assert (loaded.threshold, loaded.feature_names) == (detector.threshold, detector.feature_names)
    assert (loaded.window_s, loaded.step_s, loaded.warmup_s) == (
        detector.window_s,
        detector.step_s,
        detector.warmup_s,
    )
    assert np.array_equal(loaded.anomaly_score(X), detector.anomaly_score(X))


def test_a_file_that_does_not_hold_a_detector_is_refused(tmp_path):
    path = tmp_path / "other.joblib"
    joblib.dump({"not": "a detector"}, path)
    with pytest.raises(ValueError, match="does not hold a detector"):
        detector_io.load(path)


def test_features_other_than_the_trained_ones_are_refused():
    a_detector().check_features(NAMES)
    with pytest.raises(ValueError, match="train it again"):
        a_detector().check_features(("b", "a"))
    with pytest.raises(ValueError, match="train it again"):
        a_detector(window_s=features.WINDOW_S / 2).check_features(NAMES)
