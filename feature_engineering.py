import ast
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.feature_extraction import DictVectorizer

BASE_DIR = Path(__file__).parent
DATASET_DIR = BASE_DIR / "dataset"
MODELS_DIR = BASE_DIR / "models"


def build_features(age, sex, evidences):

    if isinstance(evidences, str):
        evidences = ast.literal_eval(evidences)

    features = {
        "age": float(age) / 100,
        "sex": str(sex)
    }

    for evidence in evidences:
        features[f"evidence:{evidence}"] = 1.0

    return features


def main():

    encoder = DictVectorizer(
        sparse=True,
        dtype=np.float32
    )

    feature_data = {}

    for split in ["train", "validate", "test"]:

        print(f"\nProcessing {split} features...")

        df = pd.read_csv(
            DATASET_DIR / f"processed_{split}.csv"
        )

        records = [
            build_features(
                row.AGE, row.SEX, row.EVIDENCES
            )
            for row in df.itertuples(index=False)
        ]

        if split == "train":
            X = encoder.fit_transform(records)
        else:
            X = encoder.transform(records)

        y = df["PATHOLOGY"].to_numpy()

        feature_data[f"X_{split}"] = X
        feature_data[f"y_{split}"] = y

        print("Feature matrix shape:", X.shape)
        print("Total labels:", len(y))

    joblib.dump(
        encoder,
        MODELS_DIR / "feature_encoder.joblib"
    )

    joblib.dump(
        feature_data,
        DATASET_DIR / "ml_features.joblib",
        compress=3
    )

    print("\nTotal features:", len(encoder.feature_names_))
    print("Feature engineering completed successfully!")


if __name__ == "__main__":
    main()