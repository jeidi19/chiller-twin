"""Scenario generator (ml/generate.py): the plan, the split and the files it writes."""

import csv
from collections import Counter
from pathlib import Path

from ml import generate as gen
from simulator.config import load_config
from simulator.faults import FAULT_KINDS, NORMAL_LABEL
from simulator.simulation import RECORD_FIELDS

BASE = load_config(Path(__file__).parent.parent / "configs" / "default.yaml")
PLAN = gen.plan(BASE)


def within(value, bounds):
    return bounds[0] <= value <= bounds[1]


def test_default_plan_has_50_normal_runs_and_15_per_fault():
    kinds = Counter(s.kind for s in PLAN)
    assert kinds == {NORMAL_LABEL: 50, **dict.fromkeys(FAULT_KINDS, 15)}
    assert [s.run_id for s in PLAN] == [f"run_{n:03d}" for n in range(110)]


def test_split_is_by_run_and_train_has_only_normal_runs():
    assert Counter(s.split for s in PLAN) == {"train": 30, "val": 42, "test": 38}
    assert {s.kind for s in PLAN if s.split == "train"} == {NORMAL_LABEL}
    for kind in FAULT_KINDS:
        splits = Counter(s.split for s in PLAN if s.kind == kind)
        assert splits == {"val": 8, "test": 7}
    normal = Counter(s.split for s in PLAN if s.kind == NORMAL_LABEL)
    assert normal == {"train": 30, "val": 10, "test": 10}


def test_plan_is_reproducible_and_depends_on_the_seed():
    assert gen.plan(BASE) == PLAN
    assert gen.plan(BASE, seed=1) != PLAN


def test_runs_do_not_share_their_conditions():
    assert len({s.config.seed for s in PLAN}) == len(PLAN)
    assert len({s.config.chiller.ambient_temp_c for s in PLAN}) > 50


def test_conditions_stay_in_their_ranges():
    for s in PLAN:
        c = s.config
        assert c.duration_s == gen.DURATION_S
        assert within(c.chiller.ambient_temp_c, gen.AMBIENT_TEMP_C)
        assert within(s.load_factor, gen.LOAD_FACTOR)
        assert c.chiller.ua_product_w_per_k == BASE.chiller.ua_product_w_per_k * s.load_factor
        assert within(c.initial.product_temp_c, gen.PRODUCT_START_C)
        assert c.initial.cell_temp_c <= c.chiller.ambient_temp_c
        assert within(len(c.door_events), gen.DOOR_OPENINGS)
        assert all(within(e.start_s, gen.DOOR_WINDOW_S) for e in c.door_events)
        assert all(within(e.duration_s, gen.DOOR_OPEN_S) for e in c.door_events)


def test_fault_runs_have_one_slow_fault_after_the_pull_down():
    for s in PLAN:
        if s.kind == NORMAL_LABEL:
            assert s.config.faults == ()
            continue
        (fault,) = s.config.faults
        assert fault.kind == s.kind
        assert within(fault.start_s, gen.FAULT_START_S)
        assert within(fault.ramp_s, gen.FAULT_RAMP_S)
        assert within(fault.max_severity, gen.FAULT_MAX_SEVERITY)
        assert fault.start_s + fault.ramp_s < s.config.duration_s  # full severity is reached


def test_setpoint_changes_happen_with_and_without_faults():
    changed = [s for s in PLAN if s.config.setpoint_changes]
    assert 0.15 < len(changed) / len(PLAN) < 0.45  # drawn with probability 0.3
    assert any(s.kind == NORMAL_LABEL for s in changed)
    assert any(s.kind != NORMAL_LABEL for s in changed)
    for s in changed:
        previous_c = BASE.controller.setpoint_c
        for change in s.config.setpoint_changes:
            assert within(change.at_s, gen.SETPOINT_CHANGE_WINDOW_S)
            assert change.setpoint_c in gen.SETPOINT_CHOICES_C
            assert change.setpoint_c != previous_c
            previous_c = change.setpoint_c


def test_small_plans_keep_every_split_populated():
    small = gen.plan(BASE, n_normal=5, n_per_fault=2)
    assert Counter(s.split for s in small if s.kind == NORMAL_LABEL) == {
        "train": 3,
        "val": 1,
        "test": 1,
    }
    for kind in FAULT_KINDS:
        assert [s.split for s in small if s.kind == kind] == ["val", "test"]


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def test_generate_writes_one_csv_per_run_and_a_manifest(tmp_path):
    (tmp_path / "runs").mkdir()
    stale = tmp_path / "runs" / "run_999.csv"
    stale.write_text("left over from a larger dataset")

    scenarios = gen.generate(tmp_path, BASE, n_normal=1, n_per_fault=1, seed=3)

    manifest = read_csv(tmp_path / "manifest.csv")
    assert not stale.exists()
    assert sorted(p.name for p in (tmp_path / "runs").iterdir()) == [
        f"{s.run_id}.csv" for s in scenarios
    ]
    assert [row["run_id"] for row in manifest] == [s.run_id for s in scenarios]
    assert [row["kind"] for row in manifest] == [NORMAL_LABEL, *FAULT_KINDS]
    assert set(manifest[0]) == set(gen.MANIFEST_FIELDS)

    samples = int(gen.DURATION_S / BASE.sample_period_s) + 1
    for row, scenario in zip(manifest, scenarios, strict=True):
        records = read_csv(tmp_path / row["file"])
        assert len(records) == samples
        assert tuple(records[0]) == RECORD_FIELDS
        labels = {r["label"] for r in records}
        if scenario.kind == NORMAL_LABEL:
            assert labels == {NORMAL_LABEL}
            assert row["fault_start_s"] == ""
        else:
            start_s = float(row["fault_start_s"])
            assert labels == {NORMAL_LABEL, scenario.kind}
            assert all(
                r["label"] == NORMAL_LABEL for r in records if float(r["sim_time_s"]) <= start_s
            )
            assert records[-1]["label"] == scenario.kind


def test_cli_reports_what_it_wrote(tmp_path, capsys):
    args = ["--out", str(tmp_path), "--normal", "1", "--per-fault", "0", "--seed", "5"]
    assert gen.main(args) == 0
    assert "Wrote 1 runs" in capsys.readouterr().out
    assert (tmp_path / "runs" / "run_000.csv").exists()
