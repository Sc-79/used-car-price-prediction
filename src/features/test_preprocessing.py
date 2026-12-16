
import pandas as pd
from pathlib import Path

from build_features import build_features
from preprocessing import create_preprocessor

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "cleaned_cars.csv"
)

TARGET = "selling_price"

# Load data
df = pd.read_csv(DATA_PATH)

# Feature engineering
df = build_features(df)

# Separate features and target
X = df.drop(columns=[TARGET])
y = df[TARGET]

print("Input Shape:", X.shape)
print("Target Shape:", y.shape)

# Create preprocessing pipeline
preprocessor = create_preprocessor()

# Fit and transform for this isolated diagnostic test
X_transformed = preprocessor.fit_transform(X)

print("\nPreprocessing Successful!")

print("Before Encoding:", X.shape)
print("After Encoding:", X_transformed.shape)

print("\nTarget Sample:")
print(y.head())

print("\nTransformed Data Sample:")
print(X_transformed[:5])
