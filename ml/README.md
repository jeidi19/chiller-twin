# ML (phase 3)

1. Generate the labelled dataset with `uv run python -m ml.generate` (done, see below).
2. Explore it in a notebook, build window features (mean, std, slope, compressor duty cycle, energy per cycle...).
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
