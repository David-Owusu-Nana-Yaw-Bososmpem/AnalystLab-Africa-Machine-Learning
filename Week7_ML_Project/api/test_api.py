from fastapi.testclient import TestClient
from main import app
client=TestClient(app)
def test_health():
    response=client.get("/health")
    assert response.status_code==200
    assert response.json()["model_loaded"] is True
def test_schema():
    response=client.get("/schema")
    assert response.status_code==200
    assert len(response.json()["required_feature_names"])>0
def test_prediction_with_empty_features():
    response=client.post("/predict",json={"features":{}})
    assert response.status_code==200
    assert response.json()["predicted_preference"] in ["No remote preference","Some remote preference","Majority remote preference"]
def test_unknown_feature_rejected():
    response=client.post("/predict",json={"features":{"not_a_real_column":"x"}})
    assert response.status_code==422
