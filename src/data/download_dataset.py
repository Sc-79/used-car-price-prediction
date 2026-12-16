
import shutil
from pathlib import Path
import kagglehub

# Project root directory
BASE_DIR = Path(__file__).resolve().parents[2]

# Destination directory
RAW_DIR = BASE_DIR / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

# Kaggle Dataset ID
DATASET_ID = "nehalbirla/vehicle-dataset-from-cardekho"

print("Starting Kaggle dataset download...")

# Download dataset
download_path = Path(
    kagglehub.dataset_download(DATASET_ID)
)

print("Download completed!")
print("Downloaded location:", download_path)

# Find the required CSV file
csv_files = list(download_path.rglob("*.csv"))

print("\nAvailable CSV files:")

for file in csv_files:
    print("-", file.name)

target_file = next(
    (
        file for file in csv_files
        if file.name.lower() == "car details v3.csv"
    ),
    None
)

if target_file is None:
    raise FileNotFoundError(
        "Car details v3.csv was not found. "
        "Check the available CSV files above."
    )

# Copy original dataset into project
destination = RAW_DIR / "Car details v3.csv"

shutil.copy2(target_file, destination)

print("\nDataset successfully copied!")
print("Project dataset location:", destination)
