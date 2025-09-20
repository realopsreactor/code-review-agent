#!/usr/bin/env python3
"""
Tests for the API endpoints
"""

import pytest
import asyncio
from fastapi.testclient import TestClient
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from api import app

client = TestClient(app)

def test_root_endpoint():
    """Test the root endpoint"""
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["message"] == "AI Code Review Agent API"
    assert data["version"] == "1.0.0"
    assert data["status"] == "running"

def test_health_endpoint():
    """Test the health check endpoint"""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "models_loaded" in data
    assert "model_info" in data

def test_models_info_endpoint():
    """Test the models info endpoint"""
    response = client.get("/models/info")
    assert response.status_code == 200
    data = response.json()
    assert "complexity_model" in data
    assert "embedder" in data
    assert "llm_reviewer" in data

def test_code_review_endpoint():
    """Test the main code review endpoint"""
    test_code = """
def hello_world():
    print("Hello, World!")
    return "Hello"
"""
    
    request_data = {
        "code": test_code,
        "language": "python",
        "review_level": "basic",
        "include_llm_review": False  # Disable to avoid external dependencies
    }
    
    response = client.post("/review", json=request_data)
    assert response.status_code == 200
    
    data = response.json()
    assert "complexity_score" in data
    assert "issues" in data
    assert "suggestions" in data
    assert "overall_rating" in data
    assert "analysis_time_ms" in data
    
    # Verify data types
    assert isinstance(data["complexity_score"], float)
    assert isinstance(data["issues"], list)
    assert isinstance(data["suggestions"], list)
    assert isinstance(data["overall_rating"], str)
    assert isinstance(data["analysis_time_ms"], int)

def test_code_review_with_context():
    """Test code review with similarity context"""
    test_code = "def add(a, b): return a + b"
    context_code = "def subtract(a, b): return a - b"
    
    request_data = {
        "code": test_code,
        "context": context_code,
        "include_similarity": True,
        "include_llm_review": False
    }
    
    response = client.post("/review", json=request_data)
    assert response.status_code == 200
    
    data = response.json()
    # Similarity might be None if embedder fails, that's OK for tests
    assert "similarity_score" in data

def test_invalid_code_review():
    """Test code review with invalid input"""
    request_data = {
        "code": "",  # Empty code should fail validation
        "language": "python"
    }
    
    response = client.post("/review", json=request_data)
    assert response.status_code == 422  # Validation error

def test_embedder_cache_clear():
    """Test clearing embedder cache"""
    # This might fail if embedder isn't loaded, which is OK for tests
    response = client.post("/embedder/clear-cache")
    # Should either succeed (200) or fail because embedder not available (503)
    assert response.status_code in [200, 503]

def test_model_training_trigger():
    """Test triggering model training"""
    response = client.post("/models/train")
    assert response.status_code == 200
    
    data = response.json()
    assert "message" in data
    assert "status" in data
