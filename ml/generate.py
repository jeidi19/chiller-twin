"""Scenario generator: the labelled dataset for the ML phase.

    python -m ml.generate --out data/dataset

Writes one CSV per simulated run (same columns as ``python -m simulator``) in ``runs/``
and a ``manifest.csv`` with one row per run: its split, the conditions drawn for it and,
for fault runs, when the fault starts and how severe it gets.

Why the dataset is built this way:

- Conditions change from run to run (ambient temperature, product load, door openings),
  so that "normal" is a family of situations and not a single trajectory.
- In some runs, with and without faults, the operator changes the setpoint: a model must
  not learn "setpoint change = fault".
- A fault run has one fault. It starts after the product has been chilled and ramps up
  slowly, as leaks and wear do, so the first hours of a fault run are normal operation.
- The split is by run, never by sample: neighbouring samples of one run are almost
  identical, so spreading them over train and test would leak the answer. ``train`` has
  normal runs only (the model learns what normal is); ``val`` and ``test`` have both.
- Everything is derived from one seed: the same command gives the same dataset.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from simulator.config import (
    DoorEvent,
    FaultSpec,
    InitialState,
    SetpointChange,
    SimulationConfig,
    load_config,
)
from simulator.faults import FAULT_KINDS, NORMAL_LABEL
from simulator.simulation import RECORD_FIELDS, iter_run

HOUR_S = 3600.0
DURATION_S = 12 * HOUR_S

# Drawn for every run. A pair is the (low, high) of a uniform distribution.
AMBIENT_TEMP_C = (20.0, 32.0)
LOAD_FACTOR = (0.6, 1.4)  # fewer or more trays: scales the product heat capacity and its UA
PRODUCT_START_C = (60.0, 80.0)
CELL_START_BELOW_AMBIENT_C = (0.0, 10.0)
DOOR_OPENINGS = (2, 8)  # how many per run, both included
DOOR_OPEN_S = (15.0, 90.0)
DOOR_WINDOW_S = (600.0, DURATION_S - 600.0)
SETPOINT_CHANGE_PROBABILITY = 0.3
SETPOINT_CHANGES = (1, 2)  # how many, in the runs that have them, both included
SETPOINT_CHOICES_C = tuple(float(c) for c in range(-24, -11))  # -24, -23, ..., -12
SETPOINT_CHANGE_WINDOW_S = (1 * HOUR_S, DURATION_S - 1 * HOUR_S)

# Drawn for fault runs only.
FAULT_START_S = (3 * HOUR_S, 6 * HOUR_S)
FAULT_RAMP_S = (1 * HOUR_S, 4 * HOUR_S)
FAULT_MAX_SEVERITY = (0.5, 1.0)

N_NORMAL = 50
N_PER_FAULT = 15
SPLITS = ("train", "val", "test")

MANIFEST_FIELDS = (
    "run_id",
    "split",
    "kind",
    "file",
    "seed",
    "duration_s",
    "ambient_temp_c",
    "load_factor",
    "initial_cell_temp_c",
    "initial_product_temp_c",
    "door_openings",
    "setpoint_changes",
    "fault_start_s",
    "fault_ramp_s",
    "fault_max_severity",
)


@dataclass(frozen=True)
class Scenario:
    """One run of the dataset: what it is, where it goes, how to simulate it."""

    run_id: str
    kind: str  # NORMAL_LABEL or one of FAULT_KINDS
    split: str  # one of SPLITS
    load_factor: float
    config: SimulationConfig


def split_for(kind: str, index: int, count: int) -> str:
    """Split of the ``index``-th of the ``count`` runs of one kind.

    Normal runs: 60 % train, 20 % val, 20 % test. Fault runs: half val (rounded up) and
    half test, never train.
    """
    if kind != NORMAL_LABEL:
        return "val" if index < (count + 1) // 2 else "test"
    n_train = round(0.6 * count)
    n_val = round(0.2 * count)
    if index < n_train:
        return "train"
    return "val" if index < n_train + n_val else "test"


def _seconds(rng: np.random.Generator, bounds: tuple[float, float]) -> float:
    return float(round(rng.uniform(*bounds)))


def draw_config(
    base: SimulationConfig, kind: str, rng: np.random.Generator
) -> tuple[SimulationConfig, float]:
    """Draw the conditions of one run; return its configuration and its load factor."""
    ambient_c = round(float(rng.uniform(*AMBIENT_TEMP_C)), 1)
    load_factor = round(float(rng.uniform(*LOAD_FACTOR)), 2)
    chiller = replace(
        base.chiller,
        ambient_temp_c=ambient_c,
        product_heat_capacity_j_per_k=base.chiller.product_heat_capacity_j_per_k * load_factor,
        ua_product_w_per_k=base.chiller.ua_product_w_per_k * load_factor,
    )
    initial = InitialState(
        cell_temp_c=round(ambient_c - float(rng.uniform(*CELL_START_BELOW_AMBIENT_C)), 1),
        product_temp_c=round(float(rng.uniform(*PRODUCT_START_C)), 1),
    )

    n_doors = int(rng.integers(DOOR_OPENINGS[0], DOOR_OPENINGS[1] + 1))
    door_events = sorted(
        (
            DoorEvent(start_s=_seconds(rng, DOOR_WINDOW_S), duration_s=_seconds(rng, DOOR_OPEN_S))
            for _ in range(n_doors)
        ),
        key=lambda event: event.start_s,
    )

    setpoint_changes = []
    if rng.random() < SETPOINT_CHANGE_PROBABILITY:
        n_changes = int(rng.integers(SETPOINT_CHANGES[0], SETPOINT_CHANGES[1] + 1))
        current_c = base.controller.setpoint_c
        for at_s in sorted(_seconds(rng, SETPOINT_CHANGE_WINDOW_S) for _ in range(n_changes)):
            current_c = float(rng.choice([c for c in SETPOINT_CHOICES_C if c != current_c]))
            setpoint_changes.append(SetpointChange(at_s=at_s, setpoint_c=current_c))

    faults = ()
    if kind != NORMAL_LABEL:
        faults = (
            FaultSpec(
                kind=kind,
                start_s=_seconds(rng, FAULT_START_S),
                ramp_s=_seconds(rng, FAULT_RAMP_S),
                max_severity=round(float(rng.uniform(*FAULT_MAX_SEVERITY)), 2),
            ),
        )

    config = replace(
        base,
        chiller=chiller,
        initial=initial,
        duration_s=DURATION_S,
        seed=int(rng.integers(0, 2**31 - 1)),  # sensor noise of this run
        door_events=tuple(door_events),
        setpoint_changes=tuple(setpoint_changes),
        faults=faults,
    )
    return config, load_factor


def plan(
    base: SimulationConfig,
    n_normal: int = N_NORMAL,
    n_per_fault: int = N_PER_FAULT,
    seed: int = 0,
) -> list[Scenario]:
    """Decide every run of the dataset, without simulating anything.

    Each run gets its own random stream, spawned from ``seed``.
    """
    kinds = [(NORMAL_LABEL, n_normal)] + [(kind, n_per_fault) for kind in FAULT_KINDS]
    streams = np.random.SeedSequence(seed).spawn(sum(count for _, count in kinds))
    scenarios: list[Scenario] = []
    for kind, count in kinds:
        for index in range(count):
            number = len(scenarios)
            config, load_factor = draw_config(base, kind, np.random.default_rng(streams[number]))
            scenarios.append(
                Scenario(
                    run_id=f"run_{number:03d}",
                    kind=kind,
                    split=split_for(kind, index, count),
                    load_factor=load_factor,
                    config=config,
                )
            )
    return scenarios


def manifest_row(scenario: Scenario) -> dict:
    config = scenario.config
    fault = config.faults[0] if config.faults else None
    return {
        "run_id": scenario.run_id,
        "split": scenario.split,
        "kind": scenario.kind,
        "file": f"runs/{scenario.run_id}.csv",
        "seed": config.seed,
        "duration_s": config.duration_s,
        "ambient_temp_c": config.chiller.ambient_temp_c,
        "load_factor": scenario.load_factor,
        "initial_cell_temp_c": config.initial.cell_temp_c,
        "initial_product_temp_c": config.initial.product_temp_c,
        "door_openings": len(config.door_events),
        "setpoint_changes": len(config.setpoint_changes),
        "fault_start_s": fault.start_s if fault else "",
        "fault_ramp_s": fault.ramp_s if fault else "",
        "fault_max_severity": fault.max_severity if fault else "",
    }


def generate(
    out_dir: Path,
    base: SimulationConfig,
    n_normal: int = N_NORMAL,
    n_per_fault: int = N_PER_FAULT,
    seed: int = 0,
) -> list[Scenario]:
    """Simulate every run of the plan and write the dataset to ``out_dir``."""
    scenarios = plan(base, n_normal, n_per_fault, seed)
    runs_dir = out_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    for stale in runs_dir.glob("run_*.csv"):  # a previous, larger dataset in the same folder
        stale.unlink()
    for scenario in scenarios:
        with (runs_dir / f"{scenario.run_id}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=RECORD_FIELDS)
            writer.writeheader()
            writer.writerows(iter_run(scenario.config))
    with (out_dir / "manifest.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(manifest_row(scenario) for scenario in scenarios)
    return scenarios


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ml.generate", description="Generate the ML dataset.")
    parser.add_argument("--config", default="configs/default.yaml", type=Path, help="the machine")
    parser.add_argument("--out", default="data/dataset", type=Path)
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--normal", default=N_NORMAL, type=int, help="normal runs")
    parser.add_argument("--per-fault", default=N_PER_FAULT, type=int, help="runs per fault kind")
    args = parser.parse_args(argv)

    started = time.perf_counter()
    scenarios = generate(args.out, load_config(args.config), args.normal, args.per_fault, args.seed)
    elapsed_s = time.perf_counter() - started

    by_split = Counter(scenario.split for scenario in scenarios)
    size_mb = sum(p.stat().st_size for p in args.out.rglob("*.csv")) / 1e6
    print(
        f"Wrote {len(scenarios)} runs to {args.out} "
        f"({', '.join(f'{split} {by_split[split]}' for split in SPLITS)}; "
        f"{size_mb:.0f} MB, {elapsed_s:.0f} s)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
