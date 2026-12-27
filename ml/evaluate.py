"""How good is a trained detector? False alarms, detected faults, detection delay.

    python -m ml.evaluate                 (the validation runs)
    python -m ml.evaluate --split test    (the test runs: once, at the very end)

What is counted, and why this way:

- **False alarms per day.** A false alarm is one stretch of consecutive windows in alarm
  while the machine is in normal operation (in a normal run, or before the fault starts),
  not every window of the stretch: an operator is called once. The rate is over the time
  spent watching normal operation.
- **Detected runs.** A fault run is detected when at least one window is in alarm after the
  fault started.
- **Delay.** From the start of the fault to the end of the first window in alarm. Faults
  start at severity zero and grow, so the delay cannot be zero: it says how small a fault
  the detector sees. *Severity at detection* says the same thing without depending on how
  fast the fault grew.
- **Recall**, by window: of the windows after the fault started, how many are in alarm. It
  is low by construction (the first windows of a fault are indistinguishable from normal),
  so it is also given on the windows where the fault is fully developed.
- **Precision**, by window: of all the windows in alarm, how many are after a fault started.

Limit: an alarm that started before the fault and is still on when the fault starts counts
both as a false alarm and as a detection with almost no delay.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ml import detector as detector_io
from ml.detector import Detector
from ml.windows import FeatureTable, feature_table, load_manifest
from simulator.config import FaultSpec
from simulator.faults import NORMAL_LABEL, severity

SECONDS_PER_DAY = 86400.0
DEFAULT_MODEL = Path("data/models/detector.joblib")


@dataclass(frozen=True)
class FaultResult:
    kind: str
    runs: int
    detected: int
    delay_h_median: float  # nan when no run was detected
    delay_h_max: float
    severity_at_detection_median: float
    recall: float  # windows in alarm, of those after the fault started
    recall_full: float  # the same, on windows where the fault is fully developed


@dataclass(frozen=True)
class Report:
    split: str
    windows: int
    normal_days: float
    false_alarms: int
    false_alarms_per_day: float
    precision: float  # nan when no window is in alarm
    faults: tuple[FaultResult, ...]


def alarm_events(alarm: np.ndarray, run_id: np.ndarray) -> int:
    """Stretches of consecutive windows in alarm, counted run by run.

    The windows of a run must be consecutive and in time order, as ``feature_table`` gives
    them.
    """
    if len(alarm) == 0:
        return 0
    starts_stretch = alarm.copy()
    same_run = run_id[1:] == run_id[:-1]
    starts_stretch[1:] &= ~(alarm[:-1] & same_run)
    return int(starts_stretch.sum())


def _ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else float("nan")


def summarise(
    alarm: np.ndarray, table: FeatureTable, manifest: list[dict], window_s: float, step_s: float
) -> Report:
    """Turn one alarm flag per window into the report. Pure: no files, no model."""
    normal = table.label == NORMAL_LABEL
    false_alarms = alarm_events(alarm[normal], table.run_id[normal])
    normal_days = float(normal.sum()) * step_s / SECONDS_PER_DAY

    runs = set(table.run_id.tolist())
    by_kind: dict[str, list[dict]] = {}
    for entry in manifest:
        if entry["kind"] != NORMAL_LABEL and entry["run_id"] in runs:
            by_kind.setdefault(entry["kind"], []).append(entry)

    results = []
    for kind, entries in by_kind.items():
        delays_h, severities, in_alarm, total, in_alarm_full, total_full = [], [], 0, 0, 0, 0
        for entry in entries:
            fault = FaultSpec(
                kind=kind,
                start_s=float(entry["fault_start_s"]),
                ramp_s=float(entry["fault_ramp_s"]),
                max_severity=float(entry["fault_max_severity"]),
            )
            faulty = (table.run_id == entry["run_id"]) & ~normal
            full = faulty & (table.end_s - window_s >= fault.start_s + fault.ramp_s)
            in_alarm += int(alarm[faulty].sum())
            total += int(faulty.sum())
            in_alarm_full += int(alarm[full].sum())
            total_full += int(full.sum())
            if alarm[faulty].any():
                first_s = float(table.end_s[faulty & alarm].min())
                delays_h.append((first_s - fault.start_s) / 3600.0)
                severities.append(severity(fault, first_s))
        results.append(
            FaultResult(
                kind=kind,
                runs=len(entries),
                detected=len(delays_h),
                delay_h_median=float(np.median(delays_h)) if delays_h else float("nan"),
                delay_h_max=float(np.max(delays_h)) if delays_h else float("nan"),
                severity_at_detection_median=(
                    float(np.median(severities)) if severities else float("nan")
                ),
                recall=_ratio(in_alarm, total),
                recall_full=_ratio(in_alarm_full, total_full),
            )
        )

    return Report(
        split="+".join(sorted(set(table.split))),
        windows=len(alarm),
        normal_days=normal_days,
        false_alarms=false_alarms,
        false_alarms_per_day=_ratio(false_alarms, normal_days),
        precision=_ratio(float(alarm[~normal].sum()), float(alarm.sum())),
        faults=tuple(results),
    )


def evaluate(detector: Detector, dataset_dir: Path, split: str) -> Report:
    table = feature_table(dataset_dir, [split])
    detector.check_features(table.names)
    return summarise(
        detector.alarms(table.x),
        table,
        load_manifest(dataset_dir),
        detector.window_s,
        detector.step_s,
    )


def to_markdown(report: Report) -> str:
    def number(value: float, pattern: str) -> str:
        return "-" if np.isnan(value) else pattern.format(value)

    lines = [
        f"Split `{report.split}`: {report.windows} windows, "
        f"{report.normal_days:.1f} days of normal operation.",
        f"False alarms: {report.false_alarms} "
        f"({number(report.false_alarms_per_day, '{:.2f}')} per day). "
        f"Precision by window: {number(report.precision, '{:.0%}')}.",
        "",
        "| Fault | Runs detected | Delay, median (max) | Severity at detection "
        "| Recall | Recall, fault fully developed |",
        "|---|---|---|---|---|---|",
    ]
    for fault in report.faults:
        lines.append(
            f"| `{fault.kind}` | {fault.detected}/{fault.runs} "
            f"| {number(fault.delay_h_median, '{:.1f} h')} "
            f"({number(fault.delay_h_max, '{:.1f} h')}) "
            f"| {number(fault.severity_at_detection_median, '{:.2f}')} "
            f"| {number(fault.recall, '{:.0%}')} | {number(fault.recall_full, '{:.0%}')} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ml.evaluate", description=__doc__.split("\n")[0])
    parser.add_argument("--model", default=DEFAULT_MODEL, type=Path)
    parser.add_argument("--data", default="data/dataset", type=Path)
    parser.add_argument(
        "--split",
        default="val",
        choices=("val", "test"),
        help="test is for the final result only: every look at it makes it less of a test",
    )
    args = parser.parse_args(argv)
    if not args.model.exists():
        print(f"error: {args.model} not found: run `python -m ml.train` first", file=sys.stderr)
        return 1
    print(to_markdown(evaluate(detector_io.load(args.model), args.data, args.split)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
