
import sys
from pathlib import Path

import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

# Project directories
BASE_DIR = Path(__file__).resolve().parents[2]

FEATURE_DIR = BASE_DIR / "src" / "features"
sys.path.insert(0, str(FEATURE_DIR))

from build_features import build_features
from preprocessing import create_preprocessor

DATA_PATH = (
    BASE_DIR / "data" / "processed" / "cleaned_cars.csv"
)

MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "selling_price"
RANDOM_STATE = 42

# 1. Load dataset
print("Loading dataset...")

df = pd.read_csv(DATA_PATH)

# 2. Feature engineering
print("Building features...")

df = build_features(df)

# 3. Separate input and target
X = df.drop(columns=[TARGET])
y = df[TARGET]

print("Input shape:", X.shape)
print("Target shape:", y.shape)

# 4. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# 5. Create Random Forest model
random_forest = RandomForestRegressor(
    n_estimators=300,
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=2,
    max_features=1.0,
    random_state=RANDOM_STATE,
    n_jobs=-1
)

# 6. Combine preprocessing and model
model_pipeline = Pipeline(
    steps=[
        ("preprocessor", create_preprocessor()),
        ("regressor", random_forest)
    ]
)

# 7. Train model
print("\nTraining Random Forest Model...")

model_pipeline.fit(X_train, y_train)

print("Model training completed!")

# 8. Save complete pipeline
model_path = MODEL_DIR / "random_forest_car_price.joblib"

joblib.dump(model_pipeline, model_path)

print("\nModel saved successfully!")
print("Model location:", model_path)

# 9. Basic prediction smoke test
sample_predictions = model_pipeline.predict(X_test.head(5))

print("\nSample predictions:")

for actual, predicted in zip(
    y_test.head(5),
    sample_predictions
):
    print(
        f"Actual: ₹{actual:,.0f} | "
        f"Predicted: ₹{predicted:,.0f}"
    )

print("\nStep 5 completed successfully!")
