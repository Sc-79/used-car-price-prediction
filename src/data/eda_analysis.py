
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "data" / "raw" / "Car details v3.csv"
FIGURE_DIR = BASE_DIR / "reports" / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH)

sns.set_theme(style="whitegrid")

print("\n========== BASIC INFORMATION ==========")
print("Rows and Columns:", df.shape)
print("\nColumns:")
print(df.columns.tolist())

print("\n========== PRICE ANALYSIS ==========")
print(df["selling_price"].describe())

print("\n========== FUEL TYPE ==========")
print(df["fuel"].value_counts())

print("\n========== TRANSMISSION ==========")
print(df["transmission"].value_counts())

print("\n========== SELLER TYPE ==========")
print(df["seller_type"].value_counts())

# 1. Selling price distribution
plt.figure(figsize=(9, 5))
sns.histplot(df["selling_price"], bins=40, kde=True)
plt.title("Distribution of Used Car Prices")
plt.xlabel("Selling Price (INR)")
plt.ylabel("Number of Cars")
plt.tight_layout()
plt.savefig(FIGURE_DIR / "price_distribution.png")
plt.close()

# 2. Car age vs selling price
current_year = 2026
df["car_age"] = current_year - df["year"]

plt.figure(figsize=(9, 5))
sns.scatterplot(
    data=df,
    x="car_age",
    y="selling_price",
    alpha=0.5
)
plt.title("Car Age vs Selling Price")
plt.tight_layout()
plt.savefig(FIGURE_DIR / "age_vs_price.png")
plt.close()

# 3. Kilometers vs selling price
plt.figure(figsize=(9, 5))
sns.scatterplot(
    data=df,
    x="km_driven",
    y="selling_price",
    alpha=0.5
)
plt.title("Kilometers Driven vs Selling Price")
plt.tight_layout()
plt.savefig(FIGURE_DIR / "km_vs_price.png")
plt.close()

# 4. Fuel type vs selling price
plt.figure(figsize=(9, 5))
sns.boxplot(
    data=df,
    x="fuel",
    y="selling_price"
)
plt.title("Fuel Type vs Selling Price")
plt.tight_layout()
plt.savefig(FIGURE_DIR / "fuel_vs_price.png")
plt.close()

print("\nVisualization completed!")
print("Charts saved in:", FIGURE_DIR)
