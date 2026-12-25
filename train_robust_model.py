import ast
import random
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from scipy.sparse import vstack
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from feature_engineering import build_features
from train_model import prepare_matrix

BASE_DIR = Path(__file__).parent

data = joblib.load(
    BASE_DIR / "dataset/ml_features.joblib"
)

encoder = joblib.load(
    BASE_DIR / "models/feature_encoder.joblib"
)

baseline = joblib.load(
    BASE_DIR / "models/disease_model.joblib"
)

train_df = pd.read_csv(
    BASE_DIR / "dataset/processed_train.csv"
)

val_df = pd.read_csv(
    BASE_DIR / "dataset/processed_validate.csv"
)


def create_partial_features(df, count, seed):

    rng = random.Random(seed)
    records = []

    for row in df.itertuples(index=False):

        evidences = ast.literal_eval(row.EVIDENCES)

        selected = rng.sample(
            evidences,
            min(count, len(evidences))
        )

        records.append(
            build_features(
                row.AGE, row.SEX, selected
            )
        )

    return prepare_matrix(
        encoder.transform(records)
    )


# Create augmented training data
matrices = [prepare_matrix(data["X_train"])]

for count in [3, 5, 10, 15]:

    print(f"Generating {count}-evidence samples...")

    matrices.append(
        create_partial_features(
            train_df, count, 42 + count
        )
    )

X_train = prepare_matrix(vstack(matrices))

y_train = np.tile(
    data["y_train"],
    len(matrices)
)

print("Augmented training records:", len(y_train))

# Train robust model
model = LogisticRegression(
    max_iter=500,
    class_weight="balanced"
)

print("\nTraining robust model...", flush=True)

model.fit(X_train, y_train)

# Compare models using validation data
results = []

for count in [3, 5, 10, 15, "Complete"]:

    if count == "Complete":
        X_val = prepare_matrix(
            data["X_validate"]
        )
    else:
        X_val = create_partial_features(
            val_df, count, 100 + count
        )

    y_val = data["y_validate"]

    for name, classifier in [
        ("Original", baseline),
        ("Robust", model)
    ]:

        predictions = classifier.predict(X_val)

        results.append({
            "Evidence Count": str(count),
            "Model": name,
            "Accuracy": accuracy_score(
                y_val, predictions
            ),
            "Macro F1": f1_score(
                y_val, predictions,
                average="macro",
                zero_division=0
            )
        })

results_df = pd.DataFrame(results)

print("\n--- ROBUST MODEL COMPARISON ---")
print(results_df.to_string(index=False))

joblib.dump(
    model,
    BASE_DIR / "models/robust_model.joblib"
)

results_df.to_csv(
    BASE_DIR / "reports/robust_model_comparison.csv",
    index=False
)

print("\nRobust model training completed!")