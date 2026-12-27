"""Training and the choice of the alarm threshold (ml/train.py), with the baseline detector."""

import numpy as np
import pytest

from ml import detector as detector_io
from ml import evaluate, features, model, train
from ml.baseline import RobustBands
from ml.train import choose_threshold

ONE_DAY_IN_TEN = 8640.0  # with ten windows this far apart, the scores cover one day
ONE_RUN = np.array(["a"] * 10)


def threshold(scores, budget, run_id=ONE_RUN):
    return choose_threshold(np.array(scores, dtype=float), run_id, ONE_DAY_IN_TEN, budget)


def test_with_no_budget_the_threshold_is_the_highest_normal_score():
    assert threshold([1, 2, 8, 9, 1, 1, 7, 1, 1, 1], budget=0) == 9.0


def test_the_threshold_is_lowered_until_the_budget_is_used_up():
    # above 7: windows 2 and 3, one alarm. Above 2 a second one appears (window 6).
    assert threshold([1, 2, 8, 9, 1, 1, 7, 1, 1, 1], budget=1) == 7.0
    assert threshold([1, 2, 8, 9, 1, 1, 7, 1, 1, 1], budget=2) == 1.0


def test_a_lower_threshold_that_merges_two_alarms_into_one_is_not_trusted():
    # above 3 there are two alarms (windows 0 and 2); above 1 they merge into one
    assert threshold([5, 3, 5, 1, 1, 1, 1, 1, 1, 1], budget=1) == 5.0


def test_alarms_are_counted_run_by_run():
    scores = [1, 1, 1, 1, 9, 9, 1, 1, 1, 1]
    assert threshold(scores, budget=1) == 1.0  # one stretch
    two_runs = np.array(["a"] * 5 + ["b"] * 5)
    assert threshold(scores, budget=1, run_id=two_runs) == 9.0  # one alarm per run


@pytest.mark.parametrize(
    "scores, budget", [([], 1), ([1.0, float("nan")], 1), ([1.0, float("inf")], 1), ([1.0], -1)]
)
def test_scores_that_cannot_give_a_threshold_are_refused(scores, budget):
    with pytest.raises(ValueError):
        choose_threshold(np.array(scores, dtype=float), np.array(["a"] * len(scores)), 600, budget)


@pytest.fixture(scope="module")
def trained(small_dataset):
    return train.train(small_dataset, RobustBands(), max_false_alarms_per_day=1.0)


def test_training_gives_a_detector_for_the_features_of_ml_features(trained):
    assert trained.feature_names == (
        "cooling_rate_c_per_min",
        "warming_rate_c_per_min",
        "power_on_w",
        "cell_sensor_error_c",
    )
    assert (trained.window_s, trained.step_s, trained.warmup_s) == (
        features.WINDOW_S,
        features.STEP_S,
        features.WARMUP_S,
    )
    assert np.isfinite(trained.threshold) and trained.threshold > 0


def test_the_baseline_sees_every_fault_within_the_alarm_budget(trained, small_dataset):
    report = evaluate.evaluate(trained, small_dataset, "val")
    assert report.false_alarms_per_day <= 1.0
    assert {fault.kind for fault in report.faults} == {
        "refrigerant_leak",
        "compressor_wear",
        "door_gasket",
        "sensor_drift",
    }
    for fault in report.faults:
        assert fault.detected == fault.runs, fault.kind
        assert fault.recall_full >= 0.9, fault.kind
        assert 0 < fault.delay_h_median < 4, fault.kind


def test_cli_trains_saves_and_reports_then_evaluate_reads_the_file(small_dataset, tmp_path, capsys):
    out = tmp_path / "models" / "detector.joblib"
    arguments = ["--data", str(small_dataset), "--out", str(out)]
    assert train.main([*arguments, "--baseline", "--max-false-alarms-per-day", "1"]) == 0
    printed = capsys.readouterr().out
    assert "RobustBands saved to" in printed and "| `sensor_drift` | 1/1 |" in printed
    assert isinstance(detector_io.load(out).model, RobustBands)

    for split in ("val", "test"):
        assert (
            evaluate.main(["--model", str(out), "--data", str(small_dataset), "--split", split])
            == 0
        )
        assert f"Split `{split}`" in capsys.readouterr().out


def test_cli_asks_for_a_budget_and_for_a_model(small_dataset, tmp_path, capsys, monkeypatch):
    arguments = ["--data", str(small_dataset), "--out", str(tmp_path / "detector.joblib")]
    monkeypatch.setattr(model, "MAX_FALSE_ALARMS_PER_DAY", None)
    assert train.main([*arguments, "--baseline"]) == 1
    assert "MAX_FALSE_ALARMS_PER_DAY" in capsys.readouterr().err

    def not_chosen():
        raise NotImplementedError("Anomaly detector not chosen yet.")

    monkeypatch.setattr(model, "build_model", not_chosen)
    assert train.main([*arguments, "--max-false-alarms-per-day", "1"]) == 1
    assert "--baseline" in capsys.readouterr().err
    assert not (tmp_path / "detector.joblib").exists()


def test_the_budget_of_ml_model_is_used_when_none_is_given(small_dataset, tmp_path, monkeypatch):
    out = tmp_path / "detector.joblib"
    monkeypatch.setattr(model, "MAX_FALSE_ALARMS_PER_DAY", 0.0)
    assert train.main(["--data", str(small_dataset), "--out", str(out), "--baseline"]) == 0
    strict = detector_io.load(out).threshold
    loose = train.train(small_dataset, RobustBands(), max_false_alarms_per_day=50.0).threshold
    assert strict > loose


def test_evaluate_cli_says_when_there_is_no_trained_detector(tmp_path, capsys):
    assert evaluate.main(["--model", str(tmp_path / "missing.joblib")]) == 1
    assert "ml.train" in capsys.readouterr().err
