import unittest
from fastapi.testclient import TestClient
import sys
import os

# Add the workspace root to Python path so we can import src.api
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.api import app

class TestSentimentAPI(unittest.TestCase):
    def setUp(self):
        # Use context manager to trigger FastAPI lifespan events (startup/shutdown)
        self.client_ctx = TestClient(app)
        self.client = self.client_ctx.__enter__()

    def tearDown(self):
        self.client_ctx.__exit__(None, None, None)

    def test_health_endpoint(self):
        """
        Tests GET /health returns 200 OK and status is 'ok'.
        """
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        
        data = response.json()
        self.assertIn("status", data)
        self.assertEqual(data["status"], "ok")
        self.assertIn("model_status", data)

    def test_predict_endpoint_positive(self):
        """
        Tests POST /predict with a valid text input.
        """
        payload = {"text": "I absolutely loved this movie, it was a masterpiece!"}
        response = self.client.post("/predict", json=payload)
        self.assertEqual(response.status_code, 200)
        
        data = response.json()
        self.assertIn("sentiment", data)
        self.assertIn("confidence", data)
        self.assertIn(data["sentiment"], ["positive", "negative"])
        self.assertTrue(0.0 <= data["confidence"] <= 1.0)

    def test_predict_endpoint_empty_text(self):
        """
        Tests POST /predict with an empty string, expecting a 422 Unprocessable Entity or 400 Bad Request.
        """
        payload = {"text": ""}
        response = self.client.post("/predict", json=payload)
        # Pydantic validation error or FastAPI exception will return 422 Unprocessable Entity for invalid schema
        self.assertEqual(response.status_code, 422)

    def test_predict_endpoint_whitespace_text(self):
        """
        Tests POST /predict with whitespace only text, which fails our custom Pydantic validator.
        """
        payload = {"text": "    "}
        response = self.client.post("/predict", json=payload)
        # Should raise a validation error (422 Unprocessable Entity) due to check_non_empty validator
        self.assertEqual(response.status_code, 422)

if __name__ == "__main__":
    unittest.main()
