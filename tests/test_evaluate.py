"""The report of a detector (ml/evaluate.py), on alarms written by hand."""

import math

import numpy as np
import pytest

from ml.evaluate import alarm_events, summarise, to_markdown
from ml.windows import FeatureTable

WINDOW_S, STEP_S = 3600.0, 600.0
LEAK = "refrigerant_leak"


def flags(text):
    return np.array([c == "1" for c in text])


def test_a_stretch_of_windows_in_alarm_is_one_alarm():
    one_run = np.array(["a"] * 8)
    assert alarm_events(flags("00000000"), one_run) == 0
    assert alarm_events(flags("01110110"), one_run) == 2
    assert alarm_events(flags("11111111"), one_run) == 1
    assert alarm_events(flags(""), np.array([], dtype=str)) == 0


def test_an_alarm_does_not_continue_from_one_run_into_the_next():
    two_runs = np.array(["a"] * 4 + ["b"] * 4)
    assert alarm_events(flags("00111100"), two_runs) == 2


def hand_made():
    """A normal run of 6 windows and a leak run of 14: the leak starts at 15000 s, takes
    an hour to reach a severity of 0.8, and the alarm comes on half an hour in."""
    ends_n = 14400.0 + STEP_S * np.arange(6)
    ends_f = 14400.0 + STEP_S * np.arange(14)
    table = FeatureTable(
        names=("x",),
        x=np.zeros((20, 1)),
        run_id=np.array(["n"] * 6 + ["f"] * 14),
        split=np.array(["val"] * 20),
        end_s=np.concatenate([ends_n, ends_f]),
        label=np.array(["normal"] * 6 + ["normal"] * 2 + [LEAK] * 12),
    )
    manifest = [
        {"run_id": "n", "kind": "normal"},
        {
            "run_id": "f",
            "kind": LEAK,
            "fault_start_s": "15000.0",
            "fault_ramp_s": "3600.0",
            "fault_max_severity": "0.8",
        },
        {"run_id": "other", "kind": "door_gasket", "fault_start_s": "1", "fault_ramp_s": "1"},
    ]
    alarm = flags("011010" + "00" + "00" + "1111111111")
    return alarm, table, manifest


def test_report_counts_false_alarms_detections_and_delay():
    report = summarise(*hand_made(), WINDOW_S, STEP_S)
    assert (report.split, report.windows) == ("val", 20)
    assert report.normal_days == pytest.approx(8 * 600 / 86400)
    assert report.false_alarms == 2
    assert report.false_alarms_per_day == pytest.approx(36.0)
    assert report.precision == pytest.approx(10 / 13)

    (leak,) = report.faults  # the run that is not in the table is left out
    assert (leak.kind, leak.runs, leak.detected) == (LEAK, 1, 1)
    assert leak.delay_h_median == leak.delay_h_max == pytest.approx(0.5)
    assert leak.severity_at_detection_median == pytest.approx(0.4)  # half the ramp to 0.8
    assert leak.recall == pytest.approx(10 / 12)
    assert leak.recall_full == pytest.approx(1.0)  # one window is all after the ramp


def test_report_of_a_detector_that_never_alarms():
    _, table, manifest = hand_made()
    report = summarise(np.zeros(20, dtype=bool), table, manifest, WINDOW_S, STEP_S)
    assert report.false_alarms == 0 and report.false_alarms_per_day == 0.0
    assert math.isnan(report.precision)
    (leak,) = report.faults
    assert leak.detected == 0 and leak.recall == 0.0
    assert math.isnan(leak.delay_h_median) and math.isnan(leak.severity_at_detection_median)
    text = to_markdown(report)
    assert "| `refrigerant_leak` | 0/1 | - (-) | - | 0% | 0% |" in text


def test_markdown_has_one_row_per_fault():
    text = to_markdown(summarise(*hand_made(), WINDOW_S, STEP_S))
    assert "False alarms: 2 (36.00 per day). Precision by window: 77%." in text
    assert "| `refrigerant_leak` | 1/1 | 0.5 h (0.5 h) | 0.40 | 83% | 100% |" in text
