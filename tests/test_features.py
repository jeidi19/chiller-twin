"""Behavioural spec of the window features (ml/features.py).

xfail until the constants are chosen and compute_features() is implemented: then remove
the ``pytestmark`` line.
"""

import math
from dataclasses import fields, replace
from functools import cache
from pathlib import Path

import numpy as np
import pytest

from ml import features
from ml import generate as gen
from ml.features import compute_features
from ml.windows import Window, iter_windows, run_from_records
from simulator.config import load_config
from simulator.simulation import iter_run

pytestmark = pytest.mark.xfail(raises=NotImplementedError, strict=True)

BASE = load_config(Path(__file__).parent.parent / "configs" / "default.yaml")
SAMPLE_S = BASE.sample_period_s


def constants():
    chosen = (features.WINDOW_S, features.STEP_S, features.WARMUP_S)
    if any(value is None for value in chosen):
        raise NotImplementedError("choose WINDOW_S, STEP_S and WARMUP_S")
    return chosen


@cache
def simulated_windows():
    """Every window of two simulated 12 h runs: a normal one and a refrigerant leak."""
    window_s, step_s, warmup_s = constants()
    scenarios = gen.plan(BASE, n_normal=1, n_per_fault=1, seed=11)[:2]
    return [
        item.window
        for scenario in scenarios
        for item in iter_windows(
            run_from_records(iter_run(scenario.config)), window_s, step_s, warmup_s
        )
    ]


def made_up_window(compressor_on, door_open=False) -> Window:
    """A window of the chosen length with a compressor that is always on, always off, ..."""
    window_s, _, _ = constants()
    n = max(2, int(window_s / SAMPLE_S))
    on = np.resize(np.asarray(compressor_on, dtype=bool), n)
    columns = {
        "sim_time_s": 20_000.0 + SAMPLE_S * np.arange(n),
        "cell_temp_c": np.where(on, -19.0, -17.0),
        "product_temp_c": np.full(n, -18.0),
        "active_setpoint_c": np.full(n, -18.0),
        "compressor_on": on,
        "compressor_power_w": np.where(on, 2000.0, 0.0),
        "door_open": np.full(n, door_open),
    }
    for column in columns.values():
        column.flags.writeable = False
    return Window(**columns)


EDGE_CASES = {
    "compressor never on": dict(compressor_on=False),
    "compressor always on": dict(compressor_on=True),
    "door always open": dict(compressor_on=True, door_open=True),
    "one switch per sample": dict(compressor_on=[True, False]),
}


def is_number(value) -> bool:
    return isinstance(value, (int, float, np.number)) and not isinstance(value, (bool, np.bool_))


def test_constants_are_chosen_and_consistent():
    window_s, step_s, warmup_s = constants()
    assert 0 < step_s <= window_s
    assert warmup_s >= 0
    assert window_s >= 2 * SAMPLE_S, "a window needs more than one sample"
    assert warmup_s + window_s + step_s <= gen.DURATION_S, "a run must give several windows"


def test_features_are_named_finite_numbers():
    windows = simulated_windows()
    assert windows
    for window in windows:
        values = compute_features(window)
        assert isinstance(values, dict) and values
        assert all(isinstance(name, str) for name in values)
        assert all(is_number(v) and math.isfinite(v) for v in values.values()), values


def test_every_window_gives_the_same_features_in_the_same_order():
    names = {tuple(compute_features(window)) for window in simulated_windows()}
    assert len(names) == 1


@pytest.mark.parametrize("case", EDGE_CASES, ids=lambda case: case.replace(" ", "-"))
def test_extreme_windows_still_give_finite_features(case):
    """No division by zero when there is no "on" time, no "off" time or no cycle."""
    values = compute_features(made_up_window(**EDGE_CASES[case]))
    assert tuple(values) == tuple(compute_features(simulated_windows()[0]))
    assert all(is_number(v) and math.isfinite(v) for v in values.values()), values


def test_compute_features_is_pure():
    window = simulated_windows()[-1]
    before = {f.name: getattr(window, f.name).copy() for f in fields(window)}
    first, second = compute_features(window), compute_features(window)
    assert first == second
    for name, column in before.items():
        assert np.array_equal(getattr(window, name), column), f"{name} was modified"


def test_features_do_not_depend_on_when_in_the_batch_the_window_is():
    """Every fault of the dataset starts after 3 h: the time itself must not be a feature."""
    window = simulated_windows()[0]
    later = replace(window, sim_time_s=window.sim_time_s + 5 * 3600.0)
    now, then = compute_features(window), compute_features(later)
    assert then == pytest.approx(now, rel=1e-6, abs=1e-9)
