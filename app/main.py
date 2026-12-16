
from pathlib import Path

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


# Project paths
BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    BASE_DIR / "models" / "best_random_forest.joblib"
)

REFERENCE_YEAR = 2026

# Create API
app = FastAPI(
    title="Used Car Price Prediction API",
    description="Predict used car selling prices using Random Forest.",
    version="1.0.0"
)


# Input schema
class CarInput(BaseModel):

    brand: str = Field(min_length=1)
    year: int = Field(ge=1950, le=2026)
    km_driven: float = Field(ge=0)

    fuel: str = Field(min_length=1)
    seller_type: str = Field(min_length=1)
    transmission: str = Field(min_length=1)
    owner: str = Field(min_length=1)

    mileage: float = Field(gt=0)
    engine: float = Field(gt=0)
    max_power: float = Field(gt=0)
    seats: float = Field(gt=0)


# Load trained model
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Trained model not found: {MODEL_PATH}"
    )

model = joblib.load(MODEL_PATH)


@app.get("/")
def home():

    return {
        "message": "Used Car Price Prediction API is running",
        "model": "Random Forest Regressor",
        "docs": "/docs"
    }


@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model_loaded": True
    }


@app.post("/predict")
def predict_price(car: CarInput):

    try:

        # Calculate car age
        car_age = REFERENCE_YEAR - car.year

        # Prepare model input
        input_data = pd.DataFrame([{
            "km_driven": car.km_driven,
            "fuel": car.fuel.strip().title(),
            "seller_type": car.seller_type.strip(),
            "transmission": car.transmission.strip().title(),
            "owner": car.owner.strip(),
            "mileage": car.mileage,
            "engine": car.engine,
            "max_power": car.max_power,
            "seats": car.seats,
            "brand": car.brand.strip().title(),
            "car_age": car_age
        }])

        # Predict
        predicted_price = float(
            model.predict(input_data)[0]
        )

        return {
            "success": True,
            "brand": car.brand,
            "car_age": car_age,
            "predicted_price": round(predicted_price, 2),
            "currency": "INR"
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )
