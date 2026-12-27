# ML (phase 3)

1. Generate the labelled dataset with `uv run python -m ml.generate` (done, see below).
2. Cut the runs into sliding windows (`ml/windows.py`, done) and summarise each window into a
   few features (`ml/features.py`, to do).
3. Train an Isolation Forest on *normal* data only; evaluate precision/recall on the faults.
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

`uv run python -m ml.windows` prints, for every feature, its median and 5th–95th percentile per
label on the validation runs: a feature is useful for a fault when its range under that fault
leaves the range it has in normal operation. The test runs cannot be explored this way: they
are kept for the final evaluation.
