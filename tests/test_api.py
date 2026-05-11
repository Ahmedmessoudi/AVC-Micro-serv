"""
AVC Microservice V3.1 — API Tests
"""

import pytest
from httpx import AsyncClient, ASGITransport
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.main import app


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_root_endpoint():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "service" in data
    assert "endpoints" in data
    assert "disclaimer" in data
    assert "avc_classes" in data


@pytest.mark.anyio
async def test_health_endpoint():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "model_loaded" in data
    assert "vlm_loaded" in data
    assert "risk_scorer_loaded" in data


@pytest.mark.anyio
async def test_ready_endpoint():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/ready")
    assert response.status_code == 200
    data = response.json()
    assert "ready" in data


@pytest.mark.anyio
async def test_predict_endpoint_with_prompt():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/predict",
            data={"prompt": "Je suis un homme de 62 ans avec hypertension et aphasie."},
        )
    assert response.status_code in [200, 503]
    if response.status_code == 200:
        data = response.json()
        assert "avc_prediction" in data
        assert "disclaimer" in data
        assert "treatment_guidance" in data


@pytest.mark.anyio
async def test_predict_missing_prompt():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/predict")
    assert response.status_code == 422


@pytest.mark.anyio
async def test_analyze_report_no_file():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/analyze-report")
    assert response.status_code == 422


@pytest.mark.anyio
async def test_analyze_scan_no_file():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/analyze-scan")
    assert response.status_code == 422


@pytest.mark.anyio
async def test_disclaimer_in_response():
    """Verify medical disclaimer is always present."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/")
    data = response.json()
    assert "AVERTISSEMENT" in data["disclaimer"] or "WARNING" in data["disclaimer"]
