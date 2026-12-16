
import pandas as pd
from pathlib import Path

# Project root
BASE_DIR = Path(__file__).resolve().parents[2]

# Dataset path
DATA_PATH = BASE_DIR / "data" / "raw" / "Car details v3.csv"

# Check dataset exists
if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}"
    )

# Load CSV
df = pd.read_csv(DATA_PATH)

print("\n========== DATASET OVERVIEW ==========")

# Dataset shape
print("\nDataset Shape:", df.shape)

# First 5 rows
print("\n========== FIRST 5 ROWS ==========")
print(df.head())

# Column names
print("\n========== COLUMN NAMES ==========")
print(df.columns.tolist())

# Data types and missing values
print("\n========== DATA INFORMATION ==========")
df.info()

# Missing values
print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# Duplicate records
print("\n========== DUPLICATE RECORDS ==========")
print("Duplicates:", df.duplicated().sum())

# Statistical summary
print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe(include="all").T)

print("\nDataset inspection completed!")
