"""The baseline detector (ml/baseline.py): one band per feature."""

import numpy as np
import pytest

from ml.baseline import RobustBands


def normal_windows(n=500, seed=0):
    """Two features: one around 10 with spread 2, one around -5 with spread 0.1."""
    rng = np.random.default_rng(seed)
    return np.column_stack([rng.normal(10.0, 2.0, n), rng.normal(-5.0, 0.1, n)])


def test_it_learns_where_each_feature_sits_and_how_much_it_spreads():
    bands = RobustBands().fit(normal_windows(5000))
    assert bands.center_ == pytest.approx([10.0, -5.0], abs=0.1)
    assert bands.scale_ == pytest.approx([2.0, 0.1], rel=0.1)


def test_fit_returns_the_detector_and_leaves_the_data_alone():
    x = normal_windows()
    before = x.copy()
    bands = RobustBands()
    assert bands.fit(x) is bands
    bands.score_samples(x)
    assert np.array_equal(x, before)


def test_the_farther_from_normal_the_more_anomalous_also_beyond_what_training_saw():
    bands = RobustBands().fit(normal_windows())
    steps = np.array([[10.0, -5.0], [14.0, -5.0], [30.0, -5.0], [210.0, -5.0], [2010.0, -5.0]])
    scores = bands.score_samples(steps)
    assert (np.diff(scores) < 0).all()  # scikit-learn convention: lower = more anomalous
    assert scores[0] == pytest.approx(0.0, abs=0.2)
    assert scores[-1] == pytest.approx(-1000.0, rel=0.15)


def test_a_window_is_as_anomalous_as_its_worst_feature():
    bands = RobustBands().fit(normal_windows())
    distances = bands.distances(np.array([[12.0, -4.0]]))[0]
    assert distances == pytest.approx([1.0, 10.0], rel=0.15)
    assert bands.score_samples(np.array([[12.0, -4.0]]))[0] == pytest.approx(-distances[1])


def test_a_feature_that_never_changes_in_normal_operation_still_counts():
    """The compressor draws exactly 2000 W in every normal window: its spread is zero."""
    x = np.column_stack([np.full(100, 2000.0), normal_windows(100)[:, 0]])
    bands = RobustBands(min_scale_fraction=0.005).fit(x)
    assert bands.scale_[0] == pytest.approx(10.0)  # 0.5 % of 2000 W
    scores = bands.score_samples(np.array([[2000.0, 10.0], [2100.0, 10.0], [2500.0, 10.0]]))
    assert np.isfinite(scores).all()
    assert scores[1] == pytest.approx(-10.0, abs=0.5)
    assert scores[2] < scores[1] < scores[0]


def test_a_feature_constant_at_zero_does_not_break_the_scores():
    x = np.column_stack([np.zeros(50), normal_windows(50)[:, 0]])
    scores = RobustBands().fit(x).score_samples(np.array([[0.0, 10.0], [0.001, 10.0]]))
    assert np.isfinite(scores).all()
    assert scores[1] < scores[0]


def test_a_few_unusual_normal_windows_do_not_widen_the_bands():
    x = normal_windows(1000)
    x[:30, 0] = 500.0  # 3 % of the windows far away, as after a setpoint change
    bands = RobustBands().fit(x)
    assert bands.center_[0] == pytest.approx(10.0, abs=0.3)
    assert bands.scale_[0] == pytest.approx(2.0, rel=0.2)
