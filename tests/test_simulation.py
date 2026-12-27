"""Tests of the simulation loop, using a toy plant so they do not depend on model.step()."""

from dataclasses import replace
from pathlib import Path

from simulator import model
from simulator.config import load_config
from simulator.simulation import RECORD_FIELDS, run

CONFIG = load_config(Path(__file__).parent.parent / "configs" / "faults_example.yaml")


def toy_step(state, inputs, params, dt_s):
    """Cell cools 0.05 °C/s with the compressor on and warms 0.02 °C/s otherwise."""
    rate = -0.05 if inputs.compressor_on else 0.02
    new_state = replace(state, cell_temp_c=state.cell_temp_c + rate * dt_s)
    power = params.compressor_power_w if inputs.compressor_on else 0.0
    return model.PlantOutputs(new_state, power)


def test_sampling_and_record_shape():
    records = run(CONFIG, step_fn=toy_step)
    expected = int(CONFIG.duration_s / CONFIG.sample_period_s) + 1
    assert len(records) == expected
    assert set(records[0]) == set(RECORD_FIELDS)


def test_closed_loop_holds_setpoint():
    records = run(CONFIG, step_fn=toy_step)
    steady = [r["cell_temp_c"] for r in records if 3_000 < r["sim_time_s"] < 7_000]
    sp = CONFIG.controller.setpoint_c
    assert all(abs(t - sp) < 3.0 for t in steady)


def test_labels_follow_fault_schedule():
    records = run(CONFIG, step_fn=toy_step)
    fault_start = CONFIG.faults[0].start_s
    assert all(r["label"] == "normal" for r in records if r["sim_time_s"] <= fault_start)
    assert records[-1]["label"] == "refrigerant_leak"


def test_door_events_recorded():
    records = run(CONFIG, step_fn=toy_step)
    assert any(r["door_open"] for r in records)


def test_iter_run_streams_the_same_records_as_run():
    from simulator.simulation import iter_run

    assert list(iter_run(CONFIG, step_fn=toy_step)) == run(CONFIG, step_fn=toy_step)


def test_records_carry_the_setpoint_in_use():
    from simulator.control import HysteresisController
    from simulator.simulation import iter_run

    controller = HysteresisController(CONFIG.controller)
    records = iter_run(CONFIG, step_fn=toy_step, controller=controller)
    first = next(records)
    controller.params = replace(controller.params, setpoint_c=-25.0)
    second = next(records)
    assert first["active_setpoint_c"] == CONFIG.controller.setpoint_c
    assert second["active_setpoint_c"] == -25.0


def test_scheduled_setpoint_changes_are_applied_at_their_time():
    from simulator.config import SetpointChange

    changes = (SetpointChange(at_s=9_000, setpoint_c=-22.0), SetpointChange(4_000, -12.0))
    records = run(replace(CONFIG, setpoint_changes=changes), step_fn=toy_step)
    setpoint = {r["sim_time_s"]: r["active_setpoint_c"] for r in records}
    assert setpoint[3_990] == CONFIG.controller.setpoint_c
    assert setpoint[4_000] == -12.0  # given out of order in the config, applied in time order
    assert setpoint[8_990] == -12.0
    assert setpoint[9_000] == -22.0
    assert records[-1]["active_setpoint_c"] == -22.0


def test_the_cell_follows_a_scheduled_setpoint_change():
    from simulator.config import SetpointChange

    config = replace(CONFIG, setpoint_changes=(SetpointChange(at_s=4_000, setpoint_c=-10.0),))
    records = run(config, step_fn=toy_step)
    before = [r["cell_temp_c"] for r in records if 3_000 < r["sim_time_s"] < 4_000]
    after = [r["cell_temp_c"] for r in records if 6_000 < r["sim_time_s"] < 7_000]
    assert all(abs(t - CONFIG.controller.setpoint_c) < 3.0 for t in before)
    assert all(abs(t + 10.0) < 3.0 for t in after)


def test_simulated_time_is_recorded_and_published():
    from simulator.simulation import TELEMETRY_FIELDS

    records = run(CONFIG, step_fn=toy_step)
    times = [r["sim_time_s"] for r in records]
    assert times[:3] == [0.0, CONFIG.sample_period_s, 2 * CONFIG.sample_period_s]
    assert times[-1] == CONFIG.duration_s
    assert "sim_time_s" in TELEMETRY_FIELDS
    assert set(TELEMETRY_FIELDS) == set(records[0])
