
import sys
import json
import joblib
import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV
)

from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Project paths
BASE_DIR = Path(__file__).resolve().parents[2]

FEATURE_DIR = BASE_DIR / "src" / "features"
sys.path.insert(0, str(FEATURE_DIR))

from build_features import build_features
from preprocessing import create_preprocessor

DATA_PATH = BASE_DIR / "data" / "processed" / "cleaned_cars.csv"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42

# 1. Load dataset
df = pd.read_csv(DATA_PATH)

# 2. Feature engineering
df = build_features(df)

X = df.drop(columns=["selling_price"])
y = df["selling_price"]

# 3. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE
)

# 4. Create pipeline
pipeline = Pipeline(
    steps=[
        ("preprocessor", create_preprocessor()),
        (
            "regressor",
            RandomForestRegressor(
                random_state=RANDOM_STATE,
                n_jobs=1
            )
        )
    ]
)

# 5. Hyperparameter search space
parameter_grid = {
    "regressor__n_estimators": [100, 200],
    "regressor__max_depth": [10, 20, None],
    "regressor__min_samples_split": [2, 5, 10],
    "regressor__min_samples_leaf": [1, 2, 4],
    "regressor__max_features": [0.7, 1.0]
}

# 6. Randomized Search
search = RandomizedSearchCV(
    estimator=pipeline,
    param_distributions=parameter_grid,
    n_iter=10,
    cv=3,
    scoring="neg_mean_absolute_error",
    random_state=RANDOM_STATE,
    n_jobs=-1,
    verbose=1,
    refit=True
)

print("Starting Hyperparameter Tuning...")

# Only training data is used for tuning
search.fit(X_train, y_train)

best_model = search.best_estimator_

print("\nBest Parameters:")
print(search.best_params_)

print("\nBest Cross-Validation MAE:")
print(-search.best_score_)

# 7. Evaluate tuned model on untouched test data
predictions = best_model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("\n========== TUNED MODEL RESULTS ==========")
print("MAE:", mae)
print("RMSE:", rmse)
print("R2 Score:", r2)

# 8. Save tuned model
model_path = MODEL_DIR / "best_random_forest.joblib"

joblib.dump(best_model, model_path)

# 9. Save metrics
metrics = {
    "best_parameters": search.best_params_,
    "cross_validation_mae": float(-search.best_score_),
    "test_mae": float(mae),
    "test_rmse": float(rmse),
    "test_r2": float(r2)
}

with open(REPORT_DIR / "tuned_model_metrics.json", "w") as file:
    json.dump(metrics, file, indent=4)

# 10. Feature importance
preprocessor = best_model.named_steps["preprocessor"]
regressor = best_model.named_steps["regressor"]

feature_names = preprocessor.get_feature_names_out()

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": regressor.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

importance_df.to_csv(
    REPORT_DIR / "feature_importance.csv",
    index=False
)

print("\nTop 10 Important Features:")
print(importance_df.head(10).to_string(index=False))

print("\nTuned model saved:", model_path)
print("Hyperparameter tuning completed!")

# Compare original and tuned Random Forest

original_path = MODEL_DIR / "random_forest_car_price.joblib"

original_model = joblib.load(original_path)

original_predictions = original_model.predict(X_test)

original_mae = mean_absolute_error(
    y_test, original_predictions
)

print("\n========== RANDOM FOREST COMPARISON ==========")

print("Original Random Forest MAE:", original_mae)
print("Tuned Random Forest MAE:", mae)

if mae < original_mae:
    print("Tuned Model performed better on test MAE.")
elif mae > original_mae:
    print("Original Model performed better on test MAE.")
else:
    print("Both models have equal test MAE.")
