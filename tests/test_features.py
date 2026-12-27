"""Behavioural spec of the window features (ml/features.py)."""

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

BASE = load_config(Path(__file__).parent.parent / "configs" / "default.yaml")
SAMPLE_S = BASE.sample_period_s


def constants():
    return features.WINDOW_S, features.STEP_S, features.WARMUP_S


@cache
def simulated_runs():
    """The windows of five simulated 12 h runs, by kind: a normal one and one per fault."""
    window_s, step_s, warmup_s = constants()
    return {
        scenario.kind: [
            item.window
            for item in iter_windows(
                run_from_records(iter_run(scenario.config)), window_s, step_s, warmup_s
            )
        ]
        for scenario in gen.plan(BASE, n_normal=1, n_per_fault=1, seed=11)
    }


def simulated_windows():
    return [window for windows in simulated_runs().values() for window in windows]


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


def cycling_window(cooling=-5.0, warming=1.0, hours=1.0, odd_stretch=None, door_stretches=()):
    """A made-up hour at regime: 1 min on, 5 min off, the cell moving at the given rates.

    ``odd_stretch``: ``(index, rate)`` gives one stretch (0 = first on, 1 = first off, ...)
    its own rate. ``door_stretches``: the door is open during these stretches.
    """
    n = int(hours * 3600 / SAMPLE_S)
    stretch = np.cumsum(np.resize([1, 0, 0, 0, 0, 0] + [1] + [0] * 29, n)) - 1
    on = stretch % 2 == 0
    rate = np.where(on, cooling, warming)
    if odd_stretch is not None:
        rate = np.where(stretch == odd_stretch[0], odd_stretch[1], rate)
    cell = -18.0 + np.concatenate(([0.0], np.cumsum(rate * SAMPLE_S / 60.0)[:-1]))
    columns = {
        "sim_time_s": 20_000.0 + SAMPLE_S * np.arange(n),
        "cell_temp_c": cell,
        "product_temp_c": np.full(n, float(cell.mean())),
        "active_setpoint_c": np.full(n, -18.0),
        "compressor_on": on,
        "compressor_power_w": np.where(on, 2000.0, 0.0),
        "door_open": np.isin(stretch, door_stretches),
    }
    return Window(**columns)


def test_rates_are_measured_while_the_compressor_is_on_and_while_it_is_off():
    values = compute_features(cycling_window(cooling=-5.0, warming=1.0))
    assert values["cooling_rate_c_per_min"] == pytest.approx(-5.0)
    assert values["warming_rate_c_per_min"] == pytest.approx(1.0)


def test_one_unusual_cycle_does_not_move_the_rates():
    values = compute_features(cycling_window(odd_stretch=(4, -1.0)))
    assert values["cooling_rate_c_per_min"] == pytest.approx(-5.0)


def test_stretches_with_the_door_open_are_left_out():
    """Six of the ten "off" stretches warm ten times faster, but with the door open."""
    doors = (1, 3, 5, 7, 9, 11)
    window = cycling_window(warming=1.0, door_stretches=doors)
    fast = np.where(window.door_open, 10.0, 0.0) * SAMPLE_S / 60.0
    warmer = replace(window, cell_temp_c=window.cell_temp_c + np.cumsum(fast))
    assert compute_features(warmer)["warming_rate_c_per_min"] == pytest.approx(1.0)


def test_power_is_the_mean_while_on_not_over_the_whole_window():
    assert compute_features(cycling_window())["power_on_w"] == pytest.approx(2000.0)


def product_following(cell_c, start_c):
    """Product temperature of a first-order lag behind the cell, as in the thermal model."""
    product = np.empty_like(cell_c)
    product[0] = start_c
    for i in range(len(cell_c) - 1):
        product[i + 1] = product[i] + (cell_c[i] - product[i]) * SAMPLE_S / (
            features.PRODUCT_TIME_CONSTANT_S
        )
    return product


@pytest.mark.parametrize("reads_too_high_c", [0.0, 2.0])
def test_sensor_error_is_seen_even_while_the_product_catches_up(reads_too_high_c):
    """A setpoint change mid-window: the two probes differ by degrees, the feature does not."""
    window = cycling_window()
    n = len(window)
    real_cell = np.where(np.arange(n) < n // 2, -18.0, -24.0)
    product = product_following(real_cell, start_c=-18.0)
    lagging = replace(window, cell_temp_c=real_cell + reads_too_high_c, product_temp_c=product)
    assert abs(float((product - real_cell).mean())) > 1.0
    error = compute_features(lagging)["cell_sensor_error_c"]
    assert error == pytest.approx(reads_too_high_c, abs=0.05)


def test_each_fault_moves_its_own_feature_in_a_simulated_run():
    runs = simulated_runs()
    first = {kind: compute_features(windows[0]) for kind, windows in runs.items()}
    last = {kind: compute_features(windows[-1]) for kind, windows in runs.items()}

    def change(kind, name):
        return last[kind][name] - first[kind][name]

    assert abs(change("normal", "cooling_rate_c_per_min")) < 0.3
    assert last["normal"]["power_on_w"] == pytest.approx(2000.0)
    assert abs(last["normal"]["cell_sensor_error_c"]) < 0.1

    assert change("refrigerant_leak", "cooling_rate_c_per_min") > 1.0  # cools more slowly
    assert change("refrigerant_leak", "power_on_w") < -100
    assert change("compressor_wear", "power_on_w") > 200
    assert (
        last["door_gasket"]["warming_rate_c_per_min"]
        > 1.5 * (first["door_gasket"]["warming_rate_c_per_min"])
    )
    assert change("sensor_drift", "cell_sensor_error_c") > 1.0
    for kind in ("refrigerant_leak", "compressor_wear", "door_gasket"):
        assert abs(last[kind]["cell_sensor_error_c"]) < 0.1, kind
    for name in ("cooling_rate_c_per_min", "warming_rate_c_per_min", "power_on_w"):
        assert last["sensor_drift"][name] == pytest.approx(first["sensor_drift"][name], rel=0.05)
