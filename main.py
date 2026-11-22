import os
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import requests
from fastapi import FastAPI, HTTPException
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

# ThingSpeak settings come from Render environment variables.
# Never write the keys in this file or push them to GitHub.
# THINGSPEAK_CHANNEL_ID, THINGSPEAK_READ_KEY (optional for a public channel),
# PM_FIELD, CO_FIELD, CO_TO_MGM3 (1.145 if the channel stores CO in ppm),
# STALE_AFTER_SECONDS (default 600)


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


def estimate(pm: float, co: float) -> float:
    X = pd.DataFrame({"PM_Combined": [pm], "CO": [co]})
    aqi = float(model.predict(X)[0])
    return max(0.0, min(500.0, aqi))


@app.get("/")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(r: Reading):
    aqi = estimate(r.pm_combined, r.co)
    return {"aqi": round(aqi, 1), "category": category(aqi)}


@app.get("/latest")
def latest():
    TS_CHANNEL = os.getenv("THINGSPEAK_CHANNEL_ID")
    TS_READ_KEY = os.getenv("THINGSPEAK_READ_KEY", "")
    PM_FIELD = os.getenv("PM_FIELD")
    CO_FIELD = os.getenv("CO_FIELD")
    CO_FACTOR = float(os.getenv("CO_TO_MGM3", "1.0"))
    STALE_AFTER_S = int(os.getenv("STALE_AFTER_SECONDS", "600"))

    missing = [
        name
        for name, value in {
            "THINGSPEAK_CHANNEL_ID": TS_CHANNEL,
            "PM_FIELD": PM_FIELD,
            "CO_FIELD": CO_FIELD,
        }.items()
        if not value
    ]
    if missing:
        raise HTTPException(500, "Missing environment variables: " + ", ".join(missing))

    url = f"https://api.thingspeak.com/channels/{TS_CHANNEL}/feeds/last.json"
    params = {"api_key": TS_READ_KEY} if TS_READ_KEY else {}
    try:
        resp = requests.get(url, params=params, timeout=10)
        resp.raise_for_status()
        feed = resp.json()
    except (requests.RequestException, ValueError):
        raise HTTPException(502, "Could not read from ThingSpeak")

    try:
        pm = float(feed[f"field{PM_FIELD}"])
        co = float(feed[f"field{CO_FIELD}"]) * CO_FACTOR
    except (KeyError, TypeError, ValueError):
        raise HTTPException(422, "Latest ThingSpeak entry has no usable PM or CO value")
    if pm < 0 or co < 0:
        raise HTTPException(422, "Latest ThingSpeak entry has no usable PM or CO value")

    aqi = estimate(pm, co)

    updated_at = feed.get("created_at")
    age = None
    if updated_at:
        created = datetime.fromisoformat(updated_at.replace("Z", "+00:00"))
        age = (datetime.now(timezone.utc) - created).total_seconds()

    return {
        "aqi": round(aqi, 1),
        "category": category(aqi),
        "pm_combined": pm,
        "co_mgm3": round(co, 3),
        "updated_at": updated_at,
        "age_seconds": None if age is None else round(age),
        "stale": age is None or age > STALE_AFTER_S,
    }