from pathlib import Path

import pytest

from simulator.config import load_config
from simulator.faults import FAULT_KINDS

CONFIGS = sorted(Path(__file__).parent.parent.joinpath("configs").glob("*.yaml"))


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_shipped_configs_load(path):
    config = load_config(path)
    assert config.duration_s > 0
    assert all(f.kind in FAULT_KINDS for f in config.faults)


def test_setpoint_changes_are_optional_and_loaded_from_yaml(tmp_path):
    from simulator.config import SetpointChange

    default = CONFIGS[0].parent / "default.yaml"
    assert load_config(default).setpoint_changes == ()

    scenario = tmp_path / "scenario.yaml"
    scenario.write_text(
        default.read_text() + "\nsetpoint_changes:\n  - { at_s: 1800, setpoint_c: -22.0 }\n"
    )
    assert load_config(scenario).setpoint_changes == (SetpointChange(1800, -22.0),)
