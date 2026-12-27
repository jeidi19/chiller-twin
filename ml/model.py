"""The anomaly detector and how sensitive its alarm is.

>>> TODO (Jacopo): implement ``build_model()`` and choose ``MAX_FALSE_ALARMS_PER_DAY``.
>>> The tests in ``tests/test_ml_model.py`` are ``xfail`` and start passing when it is done
>>> (then remove their ``pytestmark``). Compare your model with the baseline on the same
>>> data, with the same alarm budget:
>>>
>>>     uv run python -m ml.train --baseline --max-false-alarms-per-day 1
>>>     uv run python -m ml.train            --max-false-alarms-per-day 1
>>>
>>> Both print the same report on the validation runs.

Contract:

- ``build_model()`` returns a new, unfitted detector with the scikit-learn interface:
  ``fit(x)`` learns from normal windows only (``x``: one row per window, one column per
  feature of ``ml/features.py``); ``score_samples(x)`` returns one number per window, and
  **the lower, the more anomalous** (the scikit-learn convention);
- it is reproducible: two models built and fitted on the same data give the same scores,
  so anything random inside needs a fixed ``random_state``;
- the features have very different sizes (a power around 2000 W next to a temperature
  error around 0.01 °C) and one of them, ``power_on_w``, is exactly constant in normal
  operation: if the model needs scaling, it goes inside the model (a scikit-learn
  ``Pipeline``), so that training and the live scorer cannot apply it differently;
- ``MAX_FALSE_ALARMS_PER_DAY`` is the alarm budget: ``ml/train.py`` sets the threshold to
  the most sensitive value that still gives at most this many false alarms per day on the
  normal windows of the validation runs. A false alarm is one stretch of consecutive
  windows in alarm, not every window of it.

What the tests ask of the trained detector, on a small simulated dataset: every fault run of
the validation set is detected, within the alarm budget.

Questions worth thinking about (interviewers ask them):
- The plan said Isolation Forest. Measured on these features with a budget of one false
  alarm per day, it puts in alarm 3-5 % of the windows of a fully developed leak, wear or
  drift and misses at least half of those runs, where the baseline misses none. Why? Think
  of where a tree can place a cut, and of what happens to a point outside the range seen
  in training, or to a feature that never varies. Does that make it the wrong tool here,
  or the wrong way to use it?
- What does a learned model have to offer over one band per feature? When would the
  baseline miss a fault that a multivariate model catches?
- How many false alarms per day does an operator tolerate before ignoring the alarm? And
  what does a stricter budget cost in detection delay? Try 0.2, 1 and 5.
- The validation set holds about 4.5 days of normal operation: how small a false alarm
  rate can it measure at all?
- Why is the threshold chosen on validation runs and not on the training runs the model
  was fitted on?
- The threshold is set on normal windows only. What would change if it were tuned on the
  faults of the validation set, and why is that a risk with only four kinds of fault?
"""

from __future__ import annotations

MAX_FALSE_ALARMS_PER_DAY: float | None = None  # TODO (Jacopo): the alarm budget


def build_model():
    """Return a new, unfitted anomaly detector (``fit`` and ``score_samples``)."""
    raise NotImplementedError("Anomaly detector not chosen yet: see the docstring.")
