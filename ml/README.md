# ML (phase 3)

1. Generate the labelled dataset with `uv run python -m ml.generate` (done, see below).
2. Cut the runs into sliding windows (`ml/windows.py`) and summarise each window into four
   features (`ml/features.py`): done, see below.
3. Train an anomaly detector on *normal* data only and set its alarm threshold
   (`ml/train.py`), measure false alarms, detections and delay (`ml/evaluate.py`): done for
   the baseline, see below. The model to keep (`ml/model.py`) is still to be chosen.
4. Scoring service: reads the latest window from InfluxDB, writes `anomaly_score` back.
5. Later: classify the fault type (supervised).

## Dataset
`uv run python -m ml.generate` simulates 110 runs of 12 h in about 10 s and writes them to
`data/dataset/` (about 23 MB, not tracked by git). The same seed always gives the same files.

| File | Content |
|---|---|
| `manifest.csv` | one row per run: split, kind, conditions drawn, fault start, ramp and severity |
| `runs/run_NNN.csv` | the samples of one run, one every 10 s, same columns as `python -m simulator` |

| Kind | Runs | train | val | test |
|---|---|---|---|---|
| `normal` | 50 | 30 | 10 | 10 |
| each of the 4 faults | 15 | 0 | 8 | 7 |

- **Conditions change from run to run**: ambient temperature 20–32 °C, product load ×0.6–1.4,
  product and cell start temperatures, 2–8 door openings.
- **Setpoint changes**: in about 30 % of the runs, with and without faults, the operator moves
  the setpoint once or twice (−24…−12 °C). A model must not learn "setpoint change = fault".
- **Faults**: one per run, starting 3–6 h in, when the product is already chilled, with a ramp
  of 1–4 h up to a severity of 0.5–1. The first hours of a fault run are normal operation.
- **Split by run, never by sample**: neighbouring samples of one run are almost identical, so
  mixing them between train and test would leak the answer. `train` has normal runs only.

Ranges and counts are the constants at the top of `ml/generate.py`.

## Windows and features
A model does not see single samples: one reading of the cell temperature says nothing about a
fault. It sees a window, a stretch of consecutive samples, summarised into a few numbers.

- **`Window`** (`ml/windows.py`): the signals of the machine over a stretch of time, one numpy
  array per signal. It has no `label`, so a feature cannot look at the ground truth.
- **Cut on the simulation clock**: a window holds the samples of the last `WINDOW_S` seconds of
  `sim_time_s`, the first `WARMUP_S` seconds of a batch are skipped, and the end advances by
  `STEP_S`. A gap in the data gives a window with fewer samples, not one that covers more time.
- **Label**: the ground truth of the last sample of the window, the moment an alarm would be
  raised. The first windows of a fault are labelled as faulty while the fault is still too
  small to be seen: how late it is detected is a result to report.
- **`compute_features(window)`** (`ml/features.py`): one window in, named numbers out. The same
  function will be used for training and by the live scorer, so the two cannot drift apart.

Windows are 1 h long, one every 10 minutes, and the first 3 h of a batch (the pull-down) are
skipped: the detector watches the holding phase only.

| Feature | Normal | What moves it |
|---|---|---|
| `cooling_rate_c_per_min`, cell cooling rate while the compressor runs | −5.2 | refrigerant leak (−2.9), less so gasket and wear |
| `warming_rate_c_per_min`, cell warming rate while the compressor is off | 0.86 | door gasket (1.8) |
| `power_on_w`, power drawn while the compressor runs | 2000 | compressor wear (2520), refrigerant leak (1810) |
| `cell_sensor_error_c`, cell sensor reading minus the cell temperature the product probe implies | 0.00 | sensor drift (1.8) |

Medians over the validation windows; for the faults, over every window after the fault
started, so while it is still growing too. The reasons for each choice, with the numbers
behind them, are in the docstring of `ml/features.py`. Known limits:

- the pull-down is not watched;
- `cell_sensor_error_c` needs the product probe in place and healthy, and a product time
  constant that in this simulator is the same in every run;
- `power_on_w` is exactly 2000 W in every normal window, because the simulator adds no noise
  to the power: a model that needs some spread in each feature cannot use it as it is.

`uv run python -m ml.windows` prints, for every feature, its median and 5th–95th percentile per
label on the validation runs: a feature is useful for a fault when its range under that fault
leaves the range it has in normal operation. The test runs cannot be explored this way: they
are kept for the final evaluation.

## Training and evaluation
```
uv run python -m ml.train --baseline --max-false-alarms-per-day 1   # → data/models/detector.joblib
uv run python -m ml.evaluate                                        # the report, on the validation runs
```

Each set of runs has one job:

- **train** (30 normal runs): the model learns what normal looks like. It never sees a fault.
- **validation** (10 normal runs and 8 per fault): its normal windows set the alarm threshold,
  the most sensitive one that stays within a budget of false alarms per day; its faults show
  how well that works. The model has not seen these runs: scores on the data a model was
  fitted on are too optimistic.
- **test**: `ml.evaluate --split test`, once, for the final numbers.

What the report counts:

- **False alarm**: one stretch of consecutive windows in alarm during normal operation, not
  every window of it. An operator is called once.
- **Delay**: from the start of the fault to the first alarm. Faults start at severity zero
  and grow, so it is never zero. **Severity at detection** is the same information without
  the speed of the ramp: how small a fault the detector sees.
- **Recall**: windows in alarm among those after the fault started; also on the windows where
  the fault is fully developed.

The baseline (`ml/baseline.py`) is one band per feature: a window is as anomalous as its worst
feature, measured in usual spreads away from normal. On the validation runs, with a budget of
one false alarm per day (0.89 measured, on 4.5 days of normal operation):

| Fault | Runs detected | Delay, median (max) | Severity at detection | Recall | Recall, fault fully developed |
|---|---|---|---|---|---|
| `refrigerant_leak` | 8/8 | 0.9 h (1.0 h) | 0.20 | 94% | 100% |
| `compressor_wear` | 8/8 | 0.6 h (0.7 h) | 0.22 | 94% | 100% |
| `door_gasket` | 8/8 | 1.1 h (2.2 h) | 0.33 | 84% | 100% |
| `sensor_drift` | 8/8 | 0.3 h (0.3 h) | 0.10 | 98% | 100% |

These are validation numbers for the baseline, not the final result: the model is not chosen
yet and the test runs have not been looked at.
