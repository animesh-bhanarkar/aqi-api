from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app = FastAPI(title="AQI Prediction API")

# Allow the dashboard (a web page) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

model = joblib.load(Path(__file__).parent / "aqi_rf_model.pkl")


class Reading(BaseModel):
    pm_combined: float = Field(..., ge=0, description="PM2.5 + PM10 in ug/m3")
    co: float = Field(..., ge=0, description="CO in mg/m3")


def category(aqi: float) -> str:
    if aqi <= 50:
        return "Good"
    if aqi <= 100:
        return "Satisfactory"
    if aqi <= 200:
        return "Moderate"
    if aqi <= 300:
        return "Poor"
    if aqi <= 400:
        return "Very Poor"
    return "Severe"


@app.get("/")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(r: Reading):
    X = pd.DataFrame({"PM_Combined": [r.pm_combined], "CO": [r.co]})
    aqi = float(model.predict(X)[0])
    aqi = max(0.0, min(500.0, aqi))
    return {"aqi": round(aqi, 1), "category": category(aqi)}