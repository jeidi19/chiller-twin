"""Behavioural spec of the anomaly detector and its alarm budget (ml/model.py).

xfail until build_model() is implemented and MAX_FALSE_ALARMS_PER_DAY is chosen: then
remove the ``pytestmark`` line.
"""

import math

import numpy as np
import pytest

from ml import evaluate, model, train
from ml.detector import anomaly_score
from ml.windows import feature_table

pytestmark = pytest.mark.xfail(raises=NotImplementedError, strict=True)


def budget():
    if model.MAX_FALSE_ALARMS_PER_DAY is None:
        raise NotImplementedError("choose MAX_FALSE_ALARMS_PER_DAY")
    return model.MAX_FALSE_ALARMS_PER_DAY


def test_alarm_budget_is_chosen():
    assert math.isfinite(budget()) and budget() >= 0


def test_model_has_the_scikit_learn_interface_and_is_new_every_time():
    first, second = model.build_model(), model.build_model()
    assert first is not second
    assert callable(first.fit) and callable(first.score_samples)


def test_scores_are_finite_one_per_window(small_dataset):
    training = feature_table(small_dataset, ["train"])
    detector = model.build_model()
    detector.fit(training.x)
    scores = np.asarray(detector.score_samples(training.x))
    assert scores.shape == (len(training.x),)
    assert np.isfinite(scores).all()


def test_two_models_fitted_on_the_same_data_give_the_same_scores(small_dataset):
    training = feature_table(small_dataset, ["train"])
    validation = feature_table(small_dataset, ["val"])
    scores = []
    for _ in range(2):
        detector = model.build_model()
        detector.fit(training.x)
        scores.append(anomaly_score(detector, validation.x))
    assert np.array_equal(scores[0], scores[1])


def test_every_fault_is_detected_within_the_alarm_budget(small_dataset):
    """The bar the baseline already clears (tests/test_train.py)."""
    detector = train.train(small_dataset, model.build_model(), budget())
    report = evaluate.evaluate(detector, small_dataset, "val")
    assert report.false_alarms_per_day <= budget()
    assert len(report.faults) == 4
    for fault in report.faults:
        assert fault.detected == fault.runs, fault.kind
        assert fault.recall_full >= 0.9, f"{fault.kind}: a fully developed fault must be in alarm"
