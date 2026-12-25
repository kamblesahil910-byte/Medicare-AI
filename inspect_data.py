import pandas as pd
import json
from pathlib import Path

DATASET_DIR = Path(__file__).parent / "dataset"

# Load the first 5,000 training records
df = pd.read_csv(
    DATASET_DIR / "release_train_patients.zip",
    compression="zip",
    nrows=5000
)

# Display dataset information
print("\n--- DATASET SHAPE ---")
print(df.shape)

print("\n--- COLUMN NAMES ---")
print(df.columns.tolist())

print("\n--- FIRST 5 RECORDS ---")
print(df.head())

print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

print("\n--- DATA TYPES ---")
print(df.dtypes)

# Load disease information
with open(DATASET_DIR / "release_conditions.json", encoding="utf-8") as file:
    conditions = json.load(file)

print("\n--- TOTAL DISEASES ---")
print(len(conditions))

# Load clinical evidence information
with open(DATASET_DIR / "release_evidences.json", encoding="utf-8") as file:
    evidences = json.load(file)

print("\n--- TOTAL EVIDENCES ---")
print(len(evidences))