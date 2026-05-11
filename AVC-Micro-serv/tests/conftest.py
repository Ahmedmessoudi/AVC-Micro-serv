"""
AVC Microservice V3.1 — Test Fixtures
"""

import sys
import os
import pytest

# Ensure project root is in path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def nlp_service():
    from app.services.nlp_service import NLPService
    return NLPService()


@pytest.fixture
def fusion_service():
    from app.services.fusion_service import FusionService
    return FusionService()


@pytest.fixture
def risk_scorer():
    from app.services.risk_scorer import RiskScorer
    scorer = RiskScorer()
    scorer.load()
    return scorer


@pytest.fixture
def qwen_service():
    from app.services.qwen_service import QwenService
    return QwenService()
