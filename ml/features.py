"""Window features: the few numbers the anomaly detector sees.

``compute_features(window)`` summarises one hour of telemetry (a ``Window``, see
``ml/windows.py``) into four physical quantities, one per way the machine can go wrong:

- ``cooling_rate_c_per_min``: how fast the cell cools while the compressor runs (about
  -5.2 in normal operation). It rises towards zero when cooling capacity is lost: a
  refrigerant leak above all, to a smaller extent a worn compressor or a leaking gasket;
- ``warming_rate_c_per_min``: how fast the cell warms while the compressor is off (about
  0.85). It grows when more heat comes in from outside: a door gasket;
- ``power_on_w``: the electrical power drawn while the compressor runs (2000). Higher
  with a worn compressor, lower with a refrigerant leak;
- ``cell_sensor_error_c``: how much the cell sensor reads above the real cell temperature,
  estimated from the product probe (about 0). The only one that sees a sensor drift: the
  plant is fine and the controller is fooled, so nothing else moves.

All four are rates, levels while on, or differences: none follows the setpoint, and none
depends on when in the batch the window was taken.

Choices, made on the training and validation runs (never on the test runs):

- ``WINDOW_S`` = 1 h. A compressor cycle lasts about 7 minutes, but from 4 to 8 depending
  on ambient, load and setpoint, and 3 to 4 with a fault; a window ends at a fixed time,
  not at a compressor start. With one cycle per window the measures are dominated by
  where the cut falls. An hour holds about 8 cycles. It costs detection delay, small next
  to faults that grow over hours.
- ``WARMUP_S`` = 3 h: the pull-down is skipped. In the first hour the compressor runs half
  of the time and the product is 40 °C warmer than the cell; in every normal run the
  product is within 2 °C of the setpoint after 2 h 50 min at most. Learning the pull-down
  as normal would stretch "normal" until it covers the faults. Limit: the detector watches
  the holding phase only, not the pull-down itself.
- ``STEP_S`` = 10 min: a new score about every cycle and a half. Neighbouring windows
  overlap by 83 %, so they are far from independent: this is why the dataset is split by
  run and not by window.
- Per cycle, then the median: the rates are measured on each stretch with the compressor
  on (or off) and the window keeps their median, so one unusual cycle does not move it.
  Stretches during which the door is open are left out: there the cell warms because of
  the door, not because of the machine.
- ``cell_sensor_error_c`` uses the heat balance of the product, which exchanges heat with
  the cell air only: ``dT_product/dt = (T_cell - T_product) / tau``. Averaged over the
  window, the real cell temperature is ``mean(T_product) + tau * mean(dT_product/dt)``,
  and the feature is the measured cell temperature minus that. Without the second term
  the plain difference between the two probes stays off for two or three hours after
  every setpoint change, while the product catches up, by as much as a drift.
  Limits: it needs the product probe in place and healthy, and ``tau``
  (``PRODUCT_TIME_CONSTANT_S``) is a property of the product. In this simulator it is the
  same in every run, so the correction is almost exact; with ``tau`` wrong by 30 % the
  feature moves by up to 0.9 °C after a setpoint change (3 °C with no correction).
- No duty cycle and no starts per hour: they follow from the two rates and also move with
  ambient temperature and load, which are not measured.
- When there is nothing to measure (the compressor never ran, or never stopped, or the
  door was open all the time) the feature is 0. That is far from its normal value, so the
  window stands out, as it should: an hour of holding without a compressor start is not
  normal. It does not happen in the training and validation runs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ml.windows import Window

WINDOW_S: float = 3600.0  # length of a window
STEP_S: float = 600.0  # distance between the ends of two windows
WARMUP_S: float = 3 * 3600.0  # how much of the start of a batch to skip

# Product heat capacity / heat exchange with the cell air (configs/default.yaml: 70 kJ/K
# over 30 W/K): how slowly the product follows the cell temperature.
PRODUCT_TIME_CONSTANT_S: float = 70_000.0 / 30.0

# Fewer samples than this do not make a rate: two points always fit a line.
MIN_SAMPLES_PER_STRETCH = 3


def _rate_c_per_min(time_s: np.ndarray, temp_c: np.ndarray) -> float | None:
    """Slope of the least-squares line through the samples, in °C per minute."""
    centred_s = time_s - time_s.mean()
    spread = float(centred_s @ centred_s)
    if spread == 0.0:
        return None
    return float(centred_s @ (temp_c - temp_c.mean())) / spread * 60.0


def _median_rates(window: Window) -> tuple[float, float]:
    """Median cooling rate (compressor on) and warming rate (off) over the stretches."""
    on = window.compressor_on
    switches = np.flatnonzero(on[1:] != on[:-1]) + 1
    bounds = [0, *switches.tolist(), len(on)]
    cooling, warming = [], []
    for start, stop in zip(bounds[:-1], bounds[1:], strict=True):
        if stop - start < MIN_SAMPLES_PER_STRETCH or window.door_open[start:stop].any():
            continue
        rate = _rate_c_per_min(window.sim_time_s[start:stop], window.cell_temp_c[start:stop])
        if rate is not None:
            (cooling if on[start] else warming).append(rate)
    return (
        float(np.median(cooling)) if cooling else 0.0,
        float(np.median(warming)) if warming else 0.0,
    )


def _cell_sensor_error_c(window: Window) -> float:
    """Measured cell temperature minus the one the product probe implies."""
    time_s, product_c = window.sim_time_s, window.product_temp_c
    span_s = float(time_s[-1] - time_s[0])
    product_rate_c_per_s = float(product_c[-1] - product_c[0]) / span_s if span_s > 0 else 0.0
    implied_cell_c = float(product_c.mean()) + PRODUCT_TIME_CONSTANT_S * product_rate_c_per_s
    return float(window.cell_temp_c.mean()) - implied_cell_c


def compute_features(window: Window) -> dict[str, float]:
    """Summarise one window of telemetry into named numbers."""
    if len(window) == 0:
        raise ValueError("A window needs at least one sample")
    on = window.compressor_on
    cooling_rate, warming_rate = _median_rates(window)
    return {
        "cooling_rate_c_per_min": cooling_rate,
        "warming_rate_c_per_min": warming_rate,
        "power_on_w": float(window.compressor_power_w[on].mean()) if on.any() else 0.0,
        "cell_sensor_error_c": _cell_sensor_error_c(window),
    }
