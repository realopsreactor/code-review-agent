#!/usr/bin/env python3
"""
Quick test script to verify the API is working
"""

import requests
import json
import time

def test_api():
    """Test the main API endpoints"""
    base_url = "http://localhost:8000"
    
    print("🧪 Testing AI Code Review Agent API...")
    
    # Test 1: Root endpoint
    print("\n1. Testing root endpoint...")
    try:
        response = requests.get(f"{base_url}/")
        print(f"   Status: {response.status_code}")
        print(f"   Response: {response.json()}")
    except Exception as e:
        print(f"   Error: {e}")
    
    # Test 2: Health endpoint
    print("\n2. Testing health endpoint...")
    try:
        response = requests.get(f"{base_url}/health")
        print(f"   Status: {response.status_code}")
        health_data = response.json()
        print(f"   Status: {health_data.get('status')}")
        print(f"   Models loaded: {health_data.get('models_loaded')}")
    except Exception as e:
        print(f"   Error: {e}")
    
    # Test 3: Models info endpoint
    print("\n3. Testing models info endpoint...")
    try:
        response = requests.get(f"{base_url}/models/info")
        print(f"   Status: {response.status_code}")
        model_info = response.json()
        print(f"   Complexity model loaded: {model_info.get('complexity_model', {}).get('loaded')}")
        print(f"   Embedder loaded: {model_info.get('embedder', {}).get('loaded')}")
        print(f"   LLM reviewer loaded: {model_info.get('llm_reviewer', {}).get('loaded')}")
    except Exception as e:
        print(f"   Error: {e}")
    
    # Test 4: Code review endpoint
    print("\n4. Testing code review endpoint...")
    try:
        test_code = """
def hello_world():
    print("Hello, World!")
    return "Hello"
"""
        
        review_request = {
            "code": test_code,
            "language": "python",
            "review_level": "basic",
            "include_llm_review": False  # Disable to avoid external dependencies
        }
        
        response = requests.post(
            f"{base_url}/review",
            json=review_request,
            headers={"Content-Type": "application/json"}
        )
        print(f"   Status: {response.status_code}")
        
        if response.status_code == 200:
            review_data = response.json()
            print(f"   Complexity score: {review_data.get('complexity_score'):.3f}")
            print(f"   Overall rating: {review_data.get('overall_rating')}")
            print(f"   Issues found: {len(review_data.get('issues', []))}")
            print(f"   Analysis time: {review_data.get('analysis_time_ms')}ms")
        else:
            print(f"   Error response: {response.text}")
            
    except Exception as e:
        print(f"   Error: {e}")
    
    # Test 5: Error handling (404)
    print("\n5. Testing error handling...")
    try:
        response = requests.get(f"{base_url}/nonexistent")
        print(f"   404 Status: {response.status_code}")
        if response.status_code == 404:
            print(f"   Error response: {response.json()}")
    except Exception as e:
        print(f"   Error: {e}")
    
    print("\n✅ API testing completed!")

if __name__ == "__main__":
    print("Make sure the API is running with: python src/api.py")
    print("Waiting 3 seconds before testing...")
    time.sleep(3)
    test_api()
