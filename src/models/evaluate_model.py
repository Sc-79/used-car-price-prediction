
import sys
import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Project directories
BASE_DIR = Path(__file__).resolve().parents[2]

FEATURE_DIR = BASE_DIR / "src" / "features"
sys.path.insert(0, str(FEATURE_DIR))

from build_features import build_features
from preprocessing import create_preprocessor

DATA_PATH = BASE_DIR / "data" / "processed" / "cleaned_cars.csv"
MODEL_PATH = BASE_DIR / "models" / "random_forest_car_price.joblib"

REPORT_DIR = BASE_DIR / "reports"
REPORT_DIR.mkdir(exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH)

# Feature engineering
df = build_features(df)

# Separate features and target
X = df.drop(columns=["selling_price"])
y = df["selling_price"]

# Reproduce the same split used in training
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# Load trained Random Forest pipeline
random_forest = joblib.load(MODEL_PATH)

# Create Decision Tree pipeline
decision_tree = Pipeline(
    steps=[
        ("preprocessor", create_preprocessor()),
        (
            "regressor",
            DecisionTreeRegressor(
                max_depth=15,
                min_samples_leaf=2,
                random_state=42
            )
        )
    ]
)

# Train Decision Tree
print("Training Decision Tree...")
decision_tree.fit(X_train, y_train)

# Predict with both models
print("\nGenerating predictions...")

predictions = {
    "Decision Tree": decision_tree.predict(X_test),
    "Random Forest": random_forest.predict(X_test)
}

# Evaluation function
def evaluate_model(name, actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(actual, predicted)

    return {
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }


# Evaluate models
results = []

for name, predicted in predictions.items():

    result = evaluate_model(
        name,
        y_test,
        predicted
    )

    results.append(result)


# Create comparison table
results_df = pd.DataFrame(results)

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

# Save evaluation results
results_path = REPORT_DIR / "model_comparison.csv"

results_df.to_csv(
    results_path,
    index=False
)

# Save actual vs predicted values
prediction_df = pd.DataFrame({
    "Actual_Price": y_test.to_numpy(),
    "Decision_Tree_Prediction": predictions["Decision Tree"],
    "Random_Forest_Prediction": predictions["Random Forest"]
})

prediction_path = REPORT_DIR / "predictions.csv"

prediction_df.to_csv(
    prediction_path,
    index=False
)

# Identify the model with lower MAE
best_model = results_df.loc[
    results_df["MAE"].idxmin(),
    "Model"
]

summary = {
    "best_model_by_mae": best_model,
    "comparison": results
}

with open(
    REPORT_DIR / "evaluation_summary.json",
    "w"
) as file:
    json.dump(summary, file, indent=4)

print("\nBest Model by MAE:", best_model)
print("\nEvaluation completed successfully!")
