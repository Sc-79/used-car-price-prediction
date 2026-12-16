
import os
from dotenv import load_dotenv

load_dotenv()

PROJECT_NAME = os.getenv("PROJECT_NAME")
DATASET_ID = os.getenv("DATASET_ID")

RANDOM_STATE = int(os.getenv("RANDOM_STATE", 42))
TEST_SIZE = float(os.getenv("TEST_SIZE", 0.20))

print("Project:", PROJECT_NAME)
print("Dataset:", DATASET_ID)
print("Random State:", RANDOM_STATE)
print("Test Size:", TEST_SIZE)
