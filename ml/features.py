"""Window features: the few numbers the anomaly detector sees.

>>> TODO (Jacopo): choose ``WINDOW_S``, ``STEP_S`` and ``WARMUP_S`` and implement
>>> ``compute_features()``. The tests in ``tests/test_features.py`` are ``xfail`` and start
>>> passing when it is done (then remove their ``pytestmark``).
>>> ``uv run python -m ml.windows`` shows how each feature is distributed per label on the
>>> validation runs: use it to see whether a feature separates a fault from normal.

A ``Window`` (see ``ml/windows.py``) holds the signals of the machine over the last
``WINDOW_S`` seconds: one numpy array per signal, oldest sample first, e.g.
``window.cell_temp_c``, ``window.compressor_on``, ``window.sim_time_s``. It has no label.

Contract:

- ``compute_features(window)`` returns a ``dict`` of name -> number, not empty;
- always the same names, in the same order, for every window;
- every value is finite (no NaN, no infinity), also for a window where the compressor
  never runs, or never stops, or the door stays open: a division by "time on" or by
  "number of cycles" is where this goes wrong;
- it is a pure function: same window, same result, and the window is not modified;
- it does not depend on *when* in the batch the window was taken: the same signals
  shifted in time give the same features. In this dataset every fault starts after 3 h,
  so the time itself would "predict" the faults, and mean nothing on a real machine;
- ``WINDOW_S``, ``STEP_S`` and ``WARMUP_S`` are in simulated seconds, with
  ``0 < STEP_S <= WINDOW_S`` and ``WARMUP_S >= 0``.

Questions worth thinking about (interviewers ask them):
- How long should a window be? Compare it with the length of a compressor cycle (about
  7 minutes in normal operation): what does a duty cycle mean on half a cycle? And what
  does a long window cost in detection delay?
- ``STEP_S``: how much do two consecutive windows overlap, and what does that do to the
  number of training rows and to how independent they are?
- ``WARMUP_S``: the first part of a batch is the pull-down, with the compressor almost
  always on. Should the model learn it as normal, or not see it at all?
- The operator changes the setpoint in a third of the runs, with and without faults.
  Which features move when the setpoint moves? Can they be expressed relative to it?
- Ambient temperature and load change from run to run and are not measured. Which
  features are sensitive to them, and how wide does that make "normal"?
- ``sensor_drift`` leaves duty cycle, power and starts per hour inside the normal range.
  The sensor lies, but something else in the machine does not: what?
- Why hand-made features and not the raw samples? What would change with a model that
  learns its own features?
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ml.windows import Window

WINDOW_S: float | None = None  # TODO (Jacopo): length of a window
STEP_S: float | None = None  # TODO (Jacopo): distance between the ends of two windows
WARMUP_S: float | None = None  # TODO (Jacopo): how much of the start of a batch to skip


def compute_features(window: Window) -> dict[str, float]:
    """Summarise one window of telemetry into named numbers."""
    raise NotImplementedError("Window features not implemented yet: see the docstring.")
