import pandas as pd
from pathlib import Path

DATASET_DIR = Path(__file__).parent / "dataset"

COLUMNS = ["AGE", "SEX", "PATHOLOGY", "EVIDENCES"]


def prepare_dataset(split, fraction):
    print(f"\nProcessing {split} dataset...")

    file_path = DATASET_DIR / f"release_{split}_patients.zip"

    samples = []

    for i, chunk in enumerate(
        pd.read_csv(
            file_path,
            compression="zip",
            usecols=COLUMNS,
            chunksize=50000
        )
    ):
        sample = chunk.sample(
            frac=fraction,
            random_state=42 + i
        )

        samples.append(sample)

    df = pd.concat(samples, ignore_index=True)

    # Remove missing values
    df = df.dropna(subset=COLUMNS)

    # Save processed dataset
    output_path = DATASET_DIR / f"processed_{split}.csv"

    df.to_csv(output_path, index=False)

    print("Total records:", len(df))
    print("Total diseases:", df["PATHOLOGY"].nunique())
    print("Missing values:", df.isnull().sum().sum())
    print("Saved:", output_path.name)


prepare_dataset("train", 0.05)
prepare_dataset("validate", 0.10)
prepare_dataset("test", 0.10)

print("\nData preprocessing completed successfully!")