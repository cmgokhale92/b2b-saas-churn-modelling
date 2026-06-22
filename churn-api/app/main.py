from fastapi import FastAPI
import joblib
import pandas as pd
from schemas import ChurnPredictionRequest, ChurnPredictionResponse

def bucket(p):
    if p >= 0.7:
        return "High"
    elif p >= 0.4:
        return "Medium"
    return "Low"

app = FastAPI(title="Customer Churn API", version="1.0")

MODEL_PATH = "artifacts/b2b_saas_churn_model_sklearn_pipeline.joblib"


pipeline = joblib.load(MODEL_PATH)

@app.post("/predict")
async def predict(request: ChurnPredictionRequest) -> ChurnPredictionResponse:
    payload = pd.DataFrame([request.model_dump()])
    prediction = pipeline.predict_proba(payload)[:, 1]
    churn_prob = prediction[0]
    churn_bucket = bucket(churn_prob)
    final_response = ChurnPredictionResponse(churn_probability=churn_prob, churn_bucket=churn_bucket)
    return final_response
    