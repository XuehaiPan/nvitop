"""Regression tests for host process timing."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone, tzinfo
from unittest import TestCase
from unittest.mock import Mock, patch

from nvitop.api import HostProcess


class RunningTimeTests(TestCase):
    """Elapsed process time is independent of changes in the local UTC offset."""

    def _assert_elapsed(self, started: datetime, offset_before: int, offset_after: int) -> None:
        elapsed = timedelta(minutes=10)
        current = started + elapsed
        before = timezone(timedelta(hours=offset_before))
        after = timezone(timedelta(hours=offset_after))

        class FixedClock(datetime):
            @classmethod
            def now(cls, tz: tzinfo | None = None) -> datetime:
                if tz is None:
                    return current.astimezone(after).replace(tzinfo=None)
                return current.astimezone(tz)

            @classmethod
            def fromtimestamp(cls, timestamp: float, tz: tzinfo | None = None) -> datetime:
                if tz is None:
                    return datetime.fromtimestamp(timestamp, before).replace(tzinfo=None)
                return datetime.fromtimestamp(timestamp, tz)

        proc = Mock(spec=HostProcess)
        proc.create_time.return_value = started.timestamp()
        with patch('nvitop.api.process.datetime.datetime', FixedClock):
            assert HostProcess.running_time(proc) == elapsed

    def test_running_time_spanning_spring_forward(self) -> None:
        """The spring transition does not add an hour of elapsed process time."""
        self._assert_elapsed(datetime(2026, 3, 8, 6, 55, tzinfo=timezone.utc), -5, -4)

    def test_running_time_spanning_fall_back(self) -> None:
        """The autumn transition does not give a negative elapsed time."""
        self._assert_elapsed(datetime(2026, 11, 1, 5, 55, tzinfo=timezone.utc), -4, -5)
