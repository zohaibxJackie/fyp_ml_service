from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_predict_endpoint_missing_data():
    # Should get validation error since data is empty array
    response = client.post("/predict/", json={"data": []})
    assert response.status_code == 422

# A deeper mock test could be added here, but would require mocking the model cache
