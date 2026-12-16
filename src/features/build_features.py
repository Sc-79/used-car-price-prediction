
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "data" / "processed" / "cleaned_cars.csv"
OUTPUT_PATH = BASE_DIR / "data" / "processed" / "featured_cars.csv"

REFERENCE_YEAR = 2026


def build_features(df):

    df = df.copy()

    # Extract brand from car name
    df["brand"] = (
        df["name"]
        .astype(str)
        .str.strip()
        .str.split()
        .str[0]
        .str.title()
    )

    # Calculate car age
    df["car_age"] = REFERENCE_YEAR - df["year"]

    # Remove invalid ages
    df.loc[
        (df["car_age"] < 0) | (df["car_age"] > 50),
        "car_age"
    ] = None

    # Remove original columns
    # Name is replaced by brand
    # Year is replaced by car_age
    df = df.drop(
        columns=["name", "year", "torque"],
        errors="ignore"
    )

    return df


if __name__ == "__main__":

    df = pd.read_csv(DATA_PATH)

    print("Original Dataset:", df.shape)

    featured_df = build_features(df)

    featured_df.to_csv(OUTPUT_PATH, index=False)

    print("\nFeature Engineering Completed!")

    print("Featured Dataset:", featured_df.shape)

    print("\nNew Columns:")
    print(featured_df.columns.tolist())

    print("\nSample Data:")
    print(featured_df.head())

    print("\nSaved:", OUTPUT_PATH)
