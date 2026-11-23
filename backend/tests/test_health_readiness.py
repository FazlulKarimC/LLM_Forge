"""Core readiness checks database readiness without probing optional external services."""
from unittest.mock import AsyncMock, patch
import pytest
from fastapi.testclient import TestClient
from app.main import app


@pytest.mark.parametrize("database,expected", [("healthy", 200), ("unhealthy: schema missing", 503)])
def test_core_readiness_is_independent_of_optional_dependencies(database, expected):
    with patch("app.api.health._check_database", new_callable=AsyncMock, return_value=database), \
         patch("app.api.health._check_models", new_callable=AsyncMock, return_value="not_configured"), \
         TestClient(app) as client:
        response = client.get("/ready")
        assert response.status_code == expected
        checks = response.json()["checks"]
        assert checks["database"] == database
        assert checks["task_dispatch"] == "inline_only"
