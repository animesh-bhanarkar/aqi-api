import os
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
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
# Optional for /forecast: FORECAST_WINDOW_MINUTES (default 90), FORECAST_DAMPING (default 0.5)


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


@app.get("/forecast")
def forecast():
    """Experimental 1-hour-ahead AQI.

    Fits a straight line to the last FORECAST_WINDOW_MINUTES of PM and CO from the
    ThingSpeak channel, projects it 60 minutes ahead (damped, because trends rarely
    continue unchanged), and runs the same Random Forest on the projected values.
    This is a short-term trend projection, not a separately trained forecasting model.
    """
    TS_CHANNEL = os.getenv("THINGSPEAK_CHANNEL_ID")
    TS_READ_KEY = os.getenv("THINGSPEAK_READ_KEY", "")
    PM_FIELD = os.getenv("PM_FIELD")
    CO_FIELD = os.getenv("CO_FIELD")
    CO_FACTOR = float(os.getenv("CO_TO_MGM3", "1.0"))
    STALE_AFTER_S = int(os.getenv("STALE_AFTER_SECONDS", "600"))
    WINDOW_MIN = int(os.getenv("FORECAST_WINDOW_MINUTES", "90"))
    DAMPING = float(os.getenv("FORECAST_DAMPING", "0.5"))
    HORIZON_MIN = 60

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

    url = f"https://api.thingspeak.com/channels/{TS_CHANNEL}/feeds.json"
    params = {"minutes": WINDOW_MIN, "results": 800}
    if TS_READ_KEY:
        params["api_key"] = TS_READ_KEY
    try:
        resp = requests.get(url, params=params, timeout=15)
        resp.raise_for_status()
        feeds = resp.json().get("feeds", [])
    except (requests.RequestException, ValueError, AttributeError):
        raise HTTPException(502, "Could not read from ThingSpeak")

    times, pms, cos = [], [], []
    for feed in feeds:
        try:
            pm = float(feed[f"field{PM_FIELD}"])
            co = float(feed[f"field{CO_FIELD}"]) * CO_FACTOR
            created = datetime.fromisoformat(feed["created_at"].replace("Z", "+00:00"))
        except (KeyError, TypeError, ValueError, AttributeError):
            continue
        if pm < 0 or co < 0:
            continue
        times.append(created.timestamp())
        pms.append(pm)
        cos.append(co)

    if len(times) < 20 or times[-1] - times[0] < 20 * 60:
        raise HTTPException(503, "Not enough recent data for a forecast yet")
    age = datetime.now(timezone.utc).timestamp() - times[-1]
    if age > STALE_AFTER_S:
        raise HTTPException(503, "Sensor data is stale; no forecast")

    x = (np.array(times) - times[-1]) / 60.0  # minutes, 0 = latest sample

    def project(values):
        y = np.array(values)
        now = float(np.mean(y[-5:]))                 # smoothed current value
        slope = float(np.polyfit(x, y, 1)[0])        # change per minute over the window
        future = now + slope * HORIZON_MIN * DAMPING
        future = float(np.clip(future, 0.0, max(float(y.max()) * 1.5, now)))
        return now, future

    pm_now, pm_1h = project(pms)
    co_now, co_1h = project(cos)
    aqi_now = estimate(pm_now, co_now)
    aqi_1h = estimate(pm_1h, co_1h)
    change = aqi_1h - aqi_now
    trend = "rising" if change > 10 else "falling" if change < -10 else "steady"

    return {
        "aqi_now": round(aqi_now, 1),
        "aqi_1h": round(aqi_1h, 1),
        "category_1h": category(aqi_1h),
        "trend": trend,
        "pm_now": round(pm_now, 2),
        "pm_1h": round(pm_1h, 2),
        "co_now": round(co_now, 3),
        "co_1h": round(co_1h, 3),
        "samples": len(times),
        "window_minutes": WINDOW_MIN,
        "method": "damped linear trend of the last readings, passed through the Random Forest (experimental)",
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
