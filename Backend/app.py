from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

app = FastAPI(title="Jharkhand AI Crop Recommendation")

# Model load karo
model = joblib.load("models/crop_recommender.joblib")

class CropRequest(BaseModel):
    N: float
    P: float
    K: float
    temperature: float
    humidity: float
    ph: float
    rainfall: float

@app.post("/recommend_crop")
def recommend_crop(data: CropRequest):
    features = np.array([[data.N, data.P, data.K, data.temperature, data.humidity, data.ph, data.rainfall]])
    prediction = model.predict(features)
    return {"recommended_crop": prediction[0]}
