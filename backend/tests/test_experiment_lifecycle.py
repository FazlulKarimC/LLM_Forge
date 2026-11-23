"""
Experiment Lifecycle Regression Tests

Verifies critical fixes from Milestone 1 & 2:
1. Dispatch failure rolls back status to FAILED
2. Dashboard stats endpoint correctness
"""

import pytest
from uuid import uuid4
from fastapi.testclient import TestClient
from unittest.mock import AsyncMock, patch, MagicMock

from app.main import app
from app.core.config import settings

pytestmark = pytest.mark.usefixtures("legacy_route_identity")


@pytest.fixture
def client():
    """Create test client."""
    with TestClient(app) as c:
        yield c


class TestInlineExecutionRollback:
    """Test that inline background execution failures mark the active attempt FAILED."""

    def test_inline_execution_failure_marks_attempt_failed(self):
        """If _execute_inline fails unexpectedly, the safety net marks the attempt failed."""
        import asyncio
        from uuid import uuid4
        from app.api.experiments import _execute_inline

        exp_id = uuid4()
        primary_service = AsyncMock()
        primary_service.execute.side_effect = RuntimeError("Simulated execution failure")
        fallback_service = AsyncMock()
        fallback_service._fail_active_attempt.return_value = True

        class FakeSessionCtx:
            def __init__(self, idx):
                self.idx = idx

            async def __aenter__(self):
                return self.idx

            async def __aexit__(self, *args):
                return False

        calls = iter([FakeSessionCtx(1), FakeSessionCtx(2)])

        with patch("app.core.database.async_session_maker", side_effect=lambda: next(calls)), \
             patch("app.api.experiments.ExperimentService", side_effect=[primary_service, fallback_service]):
            asyncio.run(_execute_inline(exp_id, expected_attempt=1))

        fallback_service._fail_active_attempt.assert_awaited_once_with(
            exp_id, "Execution failed (RuntimeError)", attempt=1
        )


class TestDashboardStats:
    """Test that statistics are calculated correctly."""

    @patch('app.api.experiments.ExperimentService.get_stats')
    def test_dashboard_stats_correctness(self, mock_get_stats, client):
        """
        Test that the /stats endpoint correctly returns aggregated counts.
        We mock the service layer to avoid DB connection issues in tests.
        """
        mock_get_stats.return_value = {
            "total": 10,
            "completed": 4,
            "running": 2,
            "pending": 3,
            "queued": 0,
            "failed": 1,
        }

        stats_resp = client.get(f"{settings.API_V1_PREFIX}/experiments/stats")
        assert stats_resp.status_code == 200

        stats = stats_resp.json()

        # Verify all required keys are present
        assert "total" in stats
        assert "pending" in stats
        assert "failed" in stats
        assert "completed" in stats
        assert "running" in stats
        assert "queued" in stats

        # Total should be the sum of all status counts
        calculated_total = (
            stats.get("pending", 0)
            + stats.get("running", 0)
            + stats.get("completed", 0)
            + stats.get("failed", 0)
            + stats.get("queued", 0)
        )
        assert stats["total"] == calculated_total
        assert stats["total"] == 10
