import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from guardrails.metrics import LiveMetricsTracker


def test_empty_tracker_rates_are_zero():
    tracker = LiveMetricsTracker(window_size=100)
    assert tracker.sample_size == 0
    assert tracker.schema_pass_rate() == 0.0
    assert tracker.hallucination_rate() is None


def test_records_and_computes_rates():
    tracker = LiveMetricsTracker(window_size=100)
    tracker.record(schema_passed=True, injection_passed=True, judged_hallucination=False)
    tracker.record(schema_passed=True, injection_passed=False, judged_hallucination=True)
    tracker.record(schema_passed=False, injection_passed=True, judged_hallucination=False)

    assert tracker.sample_size == 3
    assert abs(tracker.schema_pass_rate() - (2 / 3)) < 1e-9
    assert abs(tracker.injection_pass_rate() - (2 / 3)) < 1e-9
    assert abs(tracker.hallucination_rate() - (1 / 3)) < 1e-9


def test_rolling_window_drops_old_events():
    tracker = LiveMetricsTracker(window_size=2)
    tracker.record(schema_passed=False, injection_passed=True)  # will be dropped
    tracker.record(schema_passed=True, injection_passed=True)
    tracker.record(schema_passed=True, injection_passed=True)
    assert tracker.sample_size == 2
    assert tracker.schema_pass_rate() == 1.0  # the early failure aged out of the window


def test_scorecard_flags_low_sample_size():
    tracker = LiveMetricsTracker(window_size=100)
    tracker.record(schema_passed=True, injection_passed=True)
    card = tracker.scorecard()
    assert any("LOW_SAMPLE_SIZE" in f for f in card["flags"])


def test_scorecard_flags_hallucination_threshold():
    tracker = LiveMetricsTracker(window_size=100)
    for _ in range(30):
        tracker.record(schema_passed=True, injection_passed=True, judged_hallucination=True)
    card = tracker.scorecard()
    assert any("HALLUCINATION_THRESHOLD_EXCEEDED" in f for f in card["flags"])
    assert card["hallucination_rate"] == 1.0


def test_scorecard_no_flags_when_healthy():
    tracker = LiveMetricsTracker(window_size=100)
    for _ in range(50):
        tracker.record(schema_passed=True, injection_passed=True, judged_hallucination=False)
    card = tracker.scorecard()
    assert card["flags"] == []
