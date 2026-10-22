"""API related tests."""

from fastapi.testclient import TestClient

from serving.app import app

client = TestClient(app)


def test_health_check() -> None:
    """Ensure the health endpoint returns 200 OK and healthy status."""
    response = client.get("/health")
    
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}
