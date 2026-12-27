"""Windows and feature table (ml/windows.py), tested with made-up features and constants
so that they do not depend on ml/features.py being implemented."""

import csv
from pathlib import Path

import numpy as np
import pytest

from ml import features, windows
from ml import generate as gen
from ml.windows import SIGNALS, feature_table, iter_windows, load_run, run_from_records
from simulator.config import load_config
from simulator.faults import FAULT_KINDS, NORMAL_LABEL
from simulator.simulation import RECORD_FIELDS, iter_run

BASE = load_config(Path(__file__).parent.parent / "configs" / "default.yaml")
LEAK = "refrigerant_leak"


def records(times_s, fault_from_s=float("inf")):
    """Made-up records: the compressor alternates every minute, a fault starts at some time."""
    return [
        {
            "sim_time_s": float(t),
            "cell_temp_c": -18.0,
            "product_temp_c": -17.0,
            "active_setpoint_c": -18.0,
            "compressor_on": int(t // 60 % 2 == 0),
            "compressor_power_w": 2000.0 if t // 60 % 2 == 0 else 0.0,
            "door_open": 0,
            "label": LEAK if t >= fault_from_s else NORMAL_LABEL,
        }
        for t in times_s
    ]


def made_up_features(window):
    return {
        "duty": float(window.compressor_on.mean()),
        "mean_power_w": float(window.compressor_power_w.mean()),
    }


HOUR = records(range(0, 3601, 10), fault_from_s=2000)


def test_a_window_has_every_signal_of_a_record_and_no_label():
    assert tuple(name for name in RECORD_FIELDS if name != "label") == SIGNALS


def test_run_from_records_keeps_types_and_cannot_be_modified():
    run = run_from_records(HOUR)
    assert len(run.signals) == len(run.labels) == 361
    assert run.signals.cell_temp_c.dtype == float
    assert run.signals.compressor_on.dtype == bool
    assert run.signals.compressor_on[:7].tolist() == [True] * 6 + [False]
    assert run.labels[0] == NORMAL_LABEL and run.labels[-1] == LEAK
    with pytest.raises(ValueError):
        run.signals.cell_temp_c[0] = 0.0


def test_a_run_read_from_csv_equals_the_simulated_one(tmp_path):
    simulated = list(iter_run(BASE))
    path = tmp_path / "run.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RECORD_FIELDS)
        writer.writeheader()
        writer.writerows(simulated)
    from_csv, in_memory = load_run(path), run_from_records(simulated)
    for name in SIGNALS:
        assert np.array_equal(getattr(from_csv.signals, name), getattr(in_memory.signals, name))
    assert np.array_equal(from_csv.labels, in_memory.labels)
    assert in_memory.signals.door_open.any() and not in_memory.signals.door_open.all()


def test_windows_slide_on_the_simulation_clock_after_the_warm_up():
    items = list(iter_windows(run_from_records(HOUR), window_s=600, step_s=300, warmup_s=900))
    assert [item.end_s for item in items] == [1500, 1800, 2100, 2400, 2700, 3000, 3300, 3600]
    assert all(len(item.window) == 60 for item in items)
    first = items[0].window.sim_time_s
    assert (first[0], first[-1]) == (910.0, 1500.0)  # 900 < t <= 1500


def test_a_window_is_labelled_with_the_ground_truth_of_its_last_sample():
    items = list(iter_windows(run_from_records(HOUR), window_s=600, step_s=300, warmup_s=900))
    assert [item.label for item in items] == [NORMAL_LABEL] * 2 + [LEAK] * 6


def test_a_gap_in_the_data_gives_a_shorter_window_not_a_longer_time_span():
    with_gap = records(t for t in range(0, 3601, 10) if not 1000 <= t < 1200)
    items = list(iter_windows(run_from_records(with_gap), window_s=600, step_s=300, warmup_s=900))
    first = items[0].window
    assert len(first) == 40
    assert (first.sim_time_s[0], first.sim_time_s[-1]) == (910.0, 1500.0)


def test_a_run_shorter_than_warm_up_plus_window_gives_no_windows():
    run = run_from_records(records(range(0, 601, 10)))
    assert list(iter_windows(run, window_s=600, step_s=300, warmup_s=900)) == []
    assert list(iter_windows(run_from_records([]), window_s=600, step_s=300, warmup_s=0)) == []


@pytest.mark.parametrize("bad", [(0, 300, 0), (600, 0, 0), (600, 300, -1)])
def test_invalid_window_settings_are_rejected(bad):
    with pytest.raises(ValueError):
        list(iter_windows(run_from_records(HOUR), *bad))


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    """Six runs: a normal one in train, one per fault in val, a normal one in test."""
    path = tmp_path_factory.mktemp("dataset")
    gen.generate(path, BASE, n_normal=2, n_per_fault=1, seed=4)
    return path


def table(dataset, splits):
    return feature_table(dataset, splits, made_up_features, 1800, 1800, 3600)


def test_feature_table_has_one_row_per_window_of_the_chosen_split(dataset):
    val = table(dataset, ["val"])
    assert val.names == ("duty", "mean_power_w")
    assert val.x.shape == (4 * 22, 2)  # 4 runs, windows ending at 1.5 h, 2 h, ..., 12 h
    assert len(val.run_id) == len(val.split) == len(val.end_s) == len(val.label) == 88
    assert set(val.split) == {"val"}
    assert len(set(val.run_id)) == 4
    assert set(val.label) == {NORMAL_LABEL, *FAULT_KINDS}  # each fault run starts normal
    assert np.isfinite(val.x).all()
    assert val.x[:, 0].min() > 0 and val.x[:, 0].max() <= 1


def test_training_rows_are_all_normal(dataset):
    train = table(dataset, ["train"])
    assert set(train.label) == {NORMAL_LABEL}
    assert train.x.shape == (22, 2)


def test_feature_names_must_not_change_from_window_to_window(dataset):
    calls = iter(range(10**6))

    def inconsistent(window):
        return {"duty": 0.0} if next(calls) == 0 else {"other": 0.0}

    with pytest.raises(ValueError, match="always be the same"):
        feature_table(dataset, ["train"], inconsistent, 1800, 1800, 3600)


def test_feature_table_uses_ml_features_by_default(dataset):
    default = feature_table(dataset, ["train"])
    assert default.names == tuple(features.compute_features(load_first_run(dataset).signals))
    explicit = feature_table(
        dataset,
        ["train"],
        features.compute_features,
        features.WINDOW_S,
        features.STEP_S,
        features.WARMUP_S,
    )
    assert np.array_equal(default.x, explicit.x)
    assert len(default.x) == 49  # one run of 12 h: windows ending at 4 h, 4 h 10 min, ..., 12 h


def load_first_run(dataset):
    return load_run(dataset / windows.load_manifest(dataset)[0]["file"])


def test_cli_prints_the_summary_of_the_validation_runs(dataset, capsys):
    assert windows.main(["--data", str(dataset)]) == 0
    out = capsys.readouterr().out
    assert "196 windows, 4 runs" in out
    assert "cooling_rate_c_per_min" in out and "cell_sensor_error_c" in out


def test_summary_lists_every_feature_per_label(dataset):
    text = windows.summary(table(dataset, ["val"]))
    assert "88 windows, 4 runs" in text
    for word in ("duty", "mean_power_w", NORMAL_LABEL, *FAULT_KINDS):
        assert word in text


def test_cli_refuses_to_explore_the_test_split(dataset):
    with pytest.raises(SystemExit):
        windows.main(["--data", str(dataset), "--splits", "test"])
