import sqlite3
from pathlib import Path
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

FEATURES = [
    "cpi_index",
    "yoy_inflation",
    "central_bank_rate",
    "treasury_yield_10yr",
    "gdp_growth",
]

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "scenarios.db"
MODEL_PATH = BASE_DIR / "artifacts" / "ridge_model.joblib"
SCALER_PATH = BASE_DIR / "artifacts" / "scaler.joblib"
FRONTEND_PATH = BASE_DIR / "index.html"


def init_db() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS scenario_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                cpi_index REAL NOT NULL,
                yoy_inflation REAL NOT NULL,
                central_bank_rate REAL NOT NULL,
                treasury_yield_10yr REAL NOT NULL,
                gdp_growth REAL NOT NULL,
                predicted_return REAL NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
            """
        )


def insert_scenario(payload: dict, predicted_return: float) -> int:
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.execute(
            """
            INSERT INTO scenario_logs (
                cpi_index, yoy_inflation, central_bank_rate,
                treasury_yield_10yr, gdp_growth, predicted_return
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                payload["cpi_index"],
                payload["yoy_inflation"],
                payload["central_bank_rate"],
                payload["treasury_yield_10yr"],
                payload["gdp_growth"],
                predicted_return,
            ),
        )
        return int(cur.lastrowid)


def fetch_recent_scenarios(limit: int = 10) -> list[dict]:
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM scenario_logs ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


init_db()
scaler = joblib.load(SCALER_PATH)
model = joblib.load(MODEL_PATH)
optimal_alpha = getattr(model, "alpha_", getattr(model, "alpha", None))

app = FastAPI(title="AlphaStream Macro-Trading & Scenario Engine")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class MacroScenarioInput(BaseModel):
    cpi_index: float
    yoy_inflation: float
    central_bank_rate: float
    treasury_yield_10yr: float
    gdp_growth: float


@app.get("/")
def serve_dashboard():
    return FileResponse(FRONTEND_PATH)


@app.post("/api/forecast")
def forecast_scenario(payload: MacroScenarioInput):
    data = payload.model_dump()
    x = np.array([[data[col] for col in FEATURES]], dtype=float)
    try:
        pred = float(model.predict(scaler.transform(x))[0])
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc
    record_id = insert_scenario(data, pred)
    return {"id": record_id, "predicted_market_return": round(pred, 4), "alpha": optimal_alpha}


@app.get("/api/history")
def get_history():
    return {"scenarios": fetch_recent_scenarios(limit=10)}


@app.get("/api/coefficients")
def get_coefficients():
    return {
        "alpha": optimal_alpha,
        "intercept": float(model.intercept_),
        "coefficients": [
            {"feature": name, "coefficient": round(float(val), 4)}
            for name, val in zip(FEATURES, model.coef_)
        ],
    }