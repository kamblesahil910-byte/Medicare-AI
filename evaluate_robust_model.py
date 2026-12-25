import ast
import random
import joblib
import pandas as pd

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    top_k_accuracy_score
)

from feature_engineering import build_features
from train_model import prepare_matrix

BASE_DIR = Path(__file__).parent
DATASET_DIR = BASE_DIR / "dataset"

model = joblib.load(
    BASE_DIR / "models/robust_model.joblib"
)

encoder = joblib.load(
    BASE_DIR / "models/feature_encoder.joblib"
)

columns = ["AGE", "SEX", "PATHOLOGY", "EVIDENCES"]

samples = []

# Select previously unused testing records
for i, chunk in enumerate(
    pd.read_csv(
        DATASET_DIR / "release_test_patients.zip",
        compression="zip",
        usecols=columns,
        chunksize=50000
    )
):

    previous = chunk.sample(
        frac=0.10,
        random_state=42 + i
    )

    unused = chunk.drop(index=previous.index)

    samples.append(
        unused.sample(
            frac=0.10,
            random_state=2026 + i
        )
    )

df = pd.concat(samples, ignore_index=True)
df = df.dropna(subset=columns)

# Exclude exact input duplicates from earlier samples
keys = ["AGE", "SEX", "EVIDENCES"]

seen = pd.concat([
    pd.read_csv(
        DATASET_DIR / f"processed_{split}.csv"
    )[keys]
    for split in ["train", "validate", "test"]
])

seen_hashes = pd.util.hash_pandas_object(
    seen, index=False
)

test_hashes = pd.util.hash_pandas_object(
    df[keys], index=False
)

df = df[~test_hashes.isin(seen_hashes)]
df = df.drop_duplicates(subset=keys)

y_test = df["PATHOLOGY"].to_numpy()

print("Independent test records:", len(df))

results = []

for count in [3, 5, 10, 15, "Complete"]:

    rng = random.Random(123)
    records = []

    for row in df.itertuples(index=False):

        evidences = ast.literal_eval(row.EVIDENCES)

        if count != "Complete":
            evidences = rng.sample(
                evidences,
                min(count, len(evidences))
            )

        records.append(
            build_features(
                row.AGE, row.SEX, evidences
            )
        )

    X = prepare_matrix(
        encoder.transform(records)
    )

    predictions = model.predict(X)
    probabilities = model.predict_proba(X)

    results.append({
        "Evidence Count": str(count),
        "Accuracy": accuracy_score(
            y_test, predictions
        ),
        "Macro F1": f1_score(
            y_test, predictions,
            average="macro",
            zero_division=0
        ),
        "Top 3 Accuracy": top_k_accuracy_score(
            y_test, probabilities,
            k=3, labels=model.classes_
        )
    })

results_df = pd.DataFrame(results)

print("\n--- FINAL TEST RESULTS ---")
print(results_df.to_string(index=False))

results_df.to_csv(
    BASE_DIR / "reports/final_test_results.csv",
    index=False
)

print("\nFinal evaluation completed successfully!")