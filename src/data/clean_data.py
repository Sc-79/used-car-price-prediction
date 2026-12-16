
import pandas as pd
import numpy as np
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parents[2]

RAW_PATH = BASE_DIR / "data" / "raw" / "Car details v3.csv"
OUTPUT_DIR = BASE_DIR / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load original data
df = pd.read_csv(RAW_PATH)

print("Original Shape:", df.shape)

# Clean column names
df.columns = df.columns.str.strip()

# Remove duplicate records
before = len(df)
df = df.drop_duplicates().copy()

print("Duplicates removed:", before - len(df))

# Clean text columns
text_columns = df.select_dtypes(
    include=["object"]
).columns

for col in text_columns:
    df[col] = df[col].str.strip()

# Convert numeric columns
numeric_columns = [
    "year",
    "selling_price",
    "km_driven",
    "seats"
]

for col in numeric_columns:
    if col in df.columns:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        )

# Extract numeric values from unit-based columns
unit_columns = [
    "mileage",
    "engine",
    "max_power"
]

for col in unit_columns:
    if col in df.columns:
        df[col] = pd.to_numeric(
            df[col].astype(str).str.extract(
                r"([-+]?\d*\.?\d+)"
            )[0],
            errors="coerce"
        )

# Remove records with invalid target values
before = len(df)

df = df[
    df["selling_price"].notna()
    & (df["selling_price"] > 0)
].copy()

print("Invalid target records removed:", before - len(df))

# Keep other missing values for later imputation
# Do not remove outliers blindly

# Save cleaned dataset
output_path = OUTPUT_DIR / "cleaned_cars.csv"

df.to_csv(output_path, index=False)

print("\n========== CLEANING SUMMARY ==========")
print("Final Shape:", df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nData Types:")
print(df.dtypes)

print("\nSaved successfully:", output_path)
