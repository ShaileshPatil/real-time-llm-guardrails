"""
metrics.py
----------------
Live (production) metrics tracking — as opposed to the offline golden-set
evaluation in golden_set.py. Offline evals answer "is this safe to launch";
live metrics answer "is it still working now." A guardrail that passed
its golden set on day one can still drift in production as traffic
patterns shift or an underlying model version changes upstream.

Also generates a governance-ready SCORECARD — the whole point of this
project (per the JD's governed-delivery language) is to make a stage-gate
review mechanical rather than a black box: a reviewer should be able to
look at one object and make a launch/no-launch call, not have to
re-derive what a pile of raw metrics means.
"""

from dataclasses import dataclass, field
from collections import deque
from datetime import datetime, timezone
from typing import Deque, Optional


@dataclass
class LiveEvent:
    timestamp: str
    schema_passed: bool
    injection_passed: bool
    judged_hallucination: Optional[bool]  # None if judge wasn't invoked for this event


@dataclass
class LiveMetricsTracker:
    """
    Rolling-window tracker for production guardrail events. Uses a fixed-
    size window (deque) rather than an all-time average specifically so
    that metrics reflect RECENT behavior — an all-time average would mask
    a recent regression by diluting it against months of good history.
    """
    window_size: int = 1000
    _events: Deque[LiveEvent] = field(default_factory=lambda: deque(maxlen=1000))

    def __post_init__(self):
        self._events = deque(maxlen=self.window_size)

    def record(self, schema_passed: bool, injection_passed: bool,
               judged_hallucination: Optional[bool] = None) -> None:
        self._events.append(LiveEvent(
            timestamp=datetime.now(timezone.utc).isoformat(),
            schema_passed=schema_passed,
            injection_passed=injection_passed,
            judged_hallucination=judged_hallucination,
        ))

    @property
    def sample_size(self) -> int:
        return len(self._events)

    def schema_pass_rate(self) -> float:
        if not self._events:
            return 0.0
        return sum(e.schema_passed for e in self._events) / len(self._events)

    def injection_pass_rate(self) -> float:
        if not self._events:
            return 0.0
        return sum(e.injection_passed for e in self._events) / len(self._events)

    def hallucination_rate(self) -> Optional[float]:
        judged = [e for e in self._events if e.judged_hallucination is not None]
        if not judged:
            return None
        return sum(e.judged_hallucination for e in judged) / len(judged)

    def scorecard(self) -> dict:
        """
        Governance-ready scorecard. Designed to answer "is this safe to
        keep running" at a glance for a Responsible AI / stage-gate
        reviewer, without them needing to interpret raw metrics.
        """
        halluc_rate = self.hallucination_rate()
        return {
            "sample_size": self.sample_size,
            "window_size": self.window_size,
            "schema_pass_rate": round(self.schema_pass_rate(), 4),
            "injection_block_rate": round(1 - self.injection_pass_rate(), 4),
            "hallucination_rate": round(halluc_rate, 4) if halluc_rate is not None else None,
            "flags": self._flags(halluc_rate),
        }

    def _flags(self, halluc_rate: Optional[float]) -> list:
        flags = []
        if self.sample_size < 30:
            flags.append("LOW_SAMPLE_SIZE: fewer than 30 events in window — metrics not yet stable.")
        if self.schema_pass_rate() < 0.95 and self.sample_size >= 30:
            flags.append("SCHEMA_DEGRADATION: schema pass rate below 95%.")
        if halluc_rate is not None and halluc_rate > 0.05 and self.sample_size >= 30:
            flags.append("HALLUCINATION_THRESHOLD_EXCEEDED: rate above 5%.")
        return flags
