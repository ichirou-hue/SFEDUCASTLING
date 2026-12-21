"""Tests for LLM quota service - in-process counter."""

from unittest.mock import patch
from datetime import date, datetime, timezone

import pytest

from backend.services.llm_quota import check_and_consume, DAILY_LIMITS


class TestCheckAndConsume:
    """check_and_consume - day-after-day quota tracking."""

    def setup_method(self):
        """Reset counter before each test."""
        from backend.services.llm_quota import _usage_counter
        _usage_counter.clear()

    def test_passes_exactly_limit_times(self):
        """check_and_consume returns True exactly `limit` times, then False."""
        limit = DAILY_LIMITS["chat"]
        from backend.services.llm_quota import _usage_counter
        _usage_counter.clear()

        for i in range(limit):
            result = check_and_consume(user_id=1, kind="chat", limit=limit)
            assert result is True, f"Iteration {i}: expected True, got False"

        # Next call should fail
        result = check_and_consume(user_id=1, kind="chat", limit=limit)
        assert result is False, f"Expected False after {limit} successful calls"

    def test_different_kinds_independent(self):
        """Different kinds don't interfere with each other."""
        from backend.services.llm_quota import _usage_counter
        _usage_counter.clear()

        # Use chat limit
        chat_limit = DAILY_LIMITS["chat"]
        for _ in range(chat_limit):
            check_and_consume(user_id=1, kind="chat", limit=chat_limit)

        # explain should still work
        explain_limit = DAILY_LIMITS["explain"]
        for _ in range(explain_limit):
            result = check_and_consume(user_id=1, kind="explain", limit=explain_limit)
            assert result is True

    def test_next_day_quota_resets(self):
        """On the next day quota is available again (fake date change)."""
        from backend.services.llm_quota import _usage_counter
        _usage_counter.clear()

        # Simulate day 1 - use up quota
        limit = DAILY_LIMITS["chat"]
        for _ in range(limit):
            check_and_consume(user_id=1, kind="chat", limit=limit)

        # Should be exhausted
        result = check_and_consume(user_id=1, kind="chat", limit=limit)
        assert result is False

        # Simulate next day by calling local_today with different date
        # We need to patch local_today to return a different date
        original_today_func = __import__(
            "backend.services.local_time", fromlist=["local_today"]
        ).local_today

        with patch(
            "backend.services.local_time.local_today",
            return_value=date(2025, 1, 2),  # next day
        ):
            result = check_and_consume(user_id=1, kind="chat", limit=limit)
            assert result is True, "Next day quota should be available"

    def test_unknown_kind_returns_false(self):
        """Unknown kind returns False."""
        from backend.services.llm_quota import _usage_counter
        _usage_counter.clear()

        result = check_and_consume(user_id=1, kind="unknown", limit=10)
        assert result is False


class TestDAILY_LIMITS:
    """Verify daily limits are configured correctly."""

    def test_limits_configured(self):
        assert DAILY_LIMITS["chat"] == 30
        assert DAILY_LIMITS["explain"] == 60
        assert DAILY_LIMITS["vision"] == 10

    def test_all_limits_positive(self):
        for kind, limit in DAILY_LIMITS.items():
            assert limit > 0, f"Limit for {kind} must be positive"