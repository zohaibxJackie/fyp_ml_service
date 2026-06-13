from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_predict_endpoint_invalid_data():
    # Should get validation error since required fields are missing
    response = client.post("/predict", json={"country": "ES"})
    assert response.status_code == 422

# A deeper mock test could be added here, but would require mocking the model cache
