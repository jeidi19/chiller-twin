"""Sliding windows over the runs: from samples to the table a model is trained on.

    python -m ml.windows            (how the features of ml/features.py look, per label)

A model does not see single samples: one reading of the cell temperature says nothing
about a fault. It sees a ``Window``, a stretch of consecutive samples, summarised into a
few numbers by ``ml.features.compute_features``. This module is the plumbing around that
function, the same for training and for the live scorer:

- ``Window``: the signals of the machine over a stretch of time. It has no ``label``, so
  a feature cannot look at the ground truth, not even by mistake;
- ``iter_windows``: cuts a run into windows on the simulation clock (``sim_time_s``);
- ``feature_table``: every window of a set of runs as one row of numbers, with the run it
  comes from and its label next to it.

A window is labelled with the ground truth of its last sample: what is true at the moment
an alarm would be raised. The first windows of a fault are therefore labelled as faulty
while the fault is still too small to be seen; how late it is detected is a result to
report, not something to hide by labelling them normal.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

from ml import features
from simulator.faults import NORMAL_LABEL

FeatureFn = Callable[["Window"], dict[str, float]]

# The test runs are looked at once, in the final evaluation: never while choosing features.
EXPLORABLE_SPLITS = ("train", "val")


@dataclass(frozen=True)
class Window:
    """Consecutive samples of one machine, oldest first: all that a feature may look at.

    One array per signal, all of the same length and read-only. The samples are normally
    10 s apart, but live data can have gaps: use ``sim_time_s`` for anything measured in
    time rather than assuming a fixed spacing.
    """

    sim_time_s: np.ndarray  # float, seconds since the batch started (simulation clock)
    cell_temp_c: np.ndarray  # float, as measured by the cell sensor
    product_temp_c: np.ndarray  # float
    active_setpoint_c: np.ndarray  # float, the setpoint in use
    compressor_on: np.ndarray  # bool
    compressor_power_w: np.ndarray  # float, 0 while the compressor is off
    door_open: np.ndarray  # bool

    def __len__(self) -> int:
        return len(self.sim_time_s)

    def cut(self, start: int, stop: int) -> Window:
        """The samples from index ``start`` (included) to ``stop`` (excluded)."""
        return Window(**{f.name: getattr(self, f.name)[start:stop] for f in fields(self)})


SIGNALS = tuple(f.name for f in fields(Window))
_BOOL_SIGNALS = ("compressor_on", "door_open")


@dataclass(frozen=True)
class Run:
    """One whole run: its signals as one long window, and the ground truth per sample."""

    signals: Window
    labels: np.ndarray  # str


@dataclass(frozen=True)
class LabelledWindow:
    window: Window
    end_s: float  # simulation time of its last sample
    label: str  # ground truth at its last sample


@dataclass(frozen=True)
class FeatureTable:
    """One row per window. ``x[i]`` holds the features of window ``i``, in ``names`` order."""

    names: tuple[str, ...]
    x: np.ndarray  # float, shape (windows, features)
    run_id: np.ndarray  # str
    split: np.ndarray  # str
    end_s: np.ndarray  # float
    label: np.ndarray  # str


def _as_bool(value) -> bool:
    return str(value).strip().lower() in ("1", "true")


def run_from_records(records: Iterable[dict]) -> Run:
    """Build a run from records as ``iter_run`` yields them, or as rows read from a CSV."""
    records = list(records)
    columns = {}
    for name in SIGNALS:
        convert, dtype = (_as_bool, bool) if name in _BOOL_SIGNALS else (float, float)
        column = np.array([convert(r[name]) for r in records], dtype=dtype)
        column.flags.writeable = False
        columns[name] = column
    labels = np.array([str(r["label"]) for r in records], dtype=str)
    labels.flags.writeable = False
    return Run(Window(**columns), labels)


def load_run(path: Path) -> Run:
    with path.open(newline="") as f:
        return run_from_records(csv.DictReader(f))


def load_manifest(dataset_dir: Path) -> list[dict]:
    with (dataset_dir / "manifest.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def iter_windows(
    run: Run, window_s: float, step_s: float, warmup_s: float
) -> Iterator[LabelledWindow]:
    """Cut one run into sliding windows, on the simulation clock.

    A window holds the samples with ``end - window_s < sim_time_s <= end``. The first
    window starts at ``warmup_s`` (the beginning of the batch is skipped), then the end
    advances by ``step_s``. Windows are cut by time, not by number of samples, so a gap in
    the data gives a window with fewer samples and not one that covers a longer time.
    """
    if window_s <= 0 or step_s <= 0 or warmup_s < 0:
        raise ValueError("window_s and step_s must be positive, warmup_s not negative")
    time_s = run.signals.sim_time_s
    if len(time_s) == 0:
        return
    end_s = warmup_s + window_s
    while end_s <= time_s[-1]:
        start = int(np.searchsorted(time_s, end_s - window_s, side="right"))
        stop = int(np.searchsorted(time_s, end_s, side="right"))
        if stop > start:
            yield LabelledWindow(
                window=run.signals.cut(start, stop),
                end_s=float(time_s[stop - 1]),
                label=str(run.labels[stop - 1]),
            )
        end_s += step_s


def _chosen(value: float | None, name: str) -> float:
    if value is None:
        raise NotImplementedError(f"Choose {name} in ml/features.py")
    return value


def feature_table(
    dataset_dir: Path,
    splits: Iterable[str],
    compute: FeatureFn | None = None,
    window_s: float | None = None,
    step_s: float | None = None,
    warmup_s: float | None = None,
) -> FeatureTable:
    """Features of every window of the runs in ``splits``.

    By default it uses ``compute_features`` and the constants of ``ml/features.py``;
    pass your own to try an idea without touching that file.
    """
    compute = compute or features.compute_features
    window_s = _chosen(features.WINDOW_S if window_s is None else window_s, "WINDOW_S")
    step_s = _chosen(features.STEP_S if step_s is None else step_s, "STEP_S")
    warmup_s = _chosen(features.WARMUP_S if warmup_s is None else warmup_s, "WARMUP_S")
    splits = set(splits)

    names: tuple[str, ...] | None = None
    rows, run_ids, row_splits, ends, labels = [], [], [], [], []
    for entry in load_manifest(dataset_dir):
        if entry["split"] not in splits:
            continue
        run = load_run(dataset_dir / entry["file"])
        for item in iter_windows(run, window_s, step_s, warmup_s):
            values = compute(item.window)
            if names is None:
                names = tuple(values)
            elif tuple(values) != names:
                raise ValueError(
                    f"compute_features returned {tuple(values)} for a window of "
                    f"{entry['run_id']}, but {names} before: the features must always be "
                    "the same, in the same order"
                )
            rows.append([float(values[name]) for name in names])
            run_ids.append(entry["run_id"])
            row_splits.append(entry["split"])
            ends.append(item.end_s)
            labels.append(item.label)
    names = names or ()
    return FeatureTable(
        names=names,
        x=np.array(rows, dtype=float).reshape(len(rows), len(names)),
        run_id=np.array(run_ids, dtype=str),
        split=np.array(row_splits, dtype=str),
        end_s=np.array(ends, dtype=float),
        label=np.array(labels, dtype=str),
    )


def summary(table: FeatureTable) -> str:
    """Per label, the median of each feature and, in brackets, its 5th-95th percentile.

    A feature is useful for a fault when its range under that fault leaves the range it
    has under ``normal``.
    """
    labels = [NORMAL_LABEL] + sorted(set(table.label) - {NORMAL_LABEL})
    lines = [f"{len(table.label)} windows, {len(set(table.run_id))} runs"]
    for column, name in enumerate(table.names):
        lines.append("")
        lines.append(name)
        for label in labels:
            values = table.x[table.label == label, column]
            if len(values) == 0:
                continue
            low, median, high = np.percentile(values, [5, 50, 95])
            lines.append(
                f"  {label:<18} {median:>12.4g}   [{low:.4g} .. {high:.4g}]   n={len(values)}"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ml.windows", description=__doc__.split("\n")[0])
    parser.add_argument("--data", default="data/dataset", type=Path)
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["val"],
        choices=EXPLORABLE_SPLITS,
        help="the test split is kept for the final evaluation",
    )
    args = parser.parse_args(argv)
    try:
        table = feature_table(args.data, args.splits)
    except NotImplementedError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(summary(table))
    return 0


if __name__ == "__main__":
    sys.exit(main())
