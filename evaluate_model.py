import ast
import random
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    top_k_accuracy_score
)

from feature_engineering import build_features
from train_model import prepare_matrix

BASE_DIR = Path(__file__).parent

# Load trained model and encoder
model = joblib.load(
    BASE_DIR / "models/disease_model.joblib"
)

encoder = joblib.load(
    BASE_DIR / "models/feature_encoder.joblib"
)

data = joblib.load(
    BASE_DIR / "dataset/ml_features.joblib"
)

X_test = prepare_matrix(data["X_test"])
y_test = data["y_test"]

results = []


def evaluate(X, name):

    predictions = model.predict(X)
    probabilities = model.predict_proba(X)

    accuracy = accuracy_score(y_test, predictions)

    f1 = f1_score(
        y_test, predictions,
        average="macro",
        zero_division=0
    )

    top3 = top_k_accuracy_score(
        y_test, probabilities,
        k=3, labels=model.classes_
    )

    print(f"\n--- {name} ---")
    print(f"Accuracy: {accuracy:.2%}")
    print(f"Macro F1 Score: {f1:.2%}")
    print(f"Top 3 Accuracy: {top3:.2%}")

    results.append({
        "Scenario": name,
        "Accuracy": accuracy,
        "Macro F1": f1,
        "Top 3 Accuracy": top3
    })

    return predictions


# Evaluate complete patient records
predictions = evaluate(
    X_test, "Complete Evidence"
)

# Save classification report
report = classification_report(
    y_test,
    predictions,
    output_dict=True,
    zero_division=0
)

pd.DataFrame(report).T.to_csv(
    BASE_DIR / "reports/classification_report.csv"
)

# Generate confusion matrix
cm = confusion_matrix(
    y_test,
    predictions,
    labels=model.classes_,
    normalize="true"
)

fig, ax = plt.subplots(
    figsize=(18, 16),
    layout="constrained"
)

sns.heatmap(
    cm,
    cmap="Blues",
    xticklabels=model.classes_,
    yticklabels=model.classes_,
    ax=ax
)

ax.set_title("Normalized Disease Confusion Matrix")
ax.set_xlabel("Predicted Disease")
ax.set_ylabel("Actual Disease")

plt.savefig(
    BASE_DIR / "reports/confusion_matrix.png",
    dpi=200
)

plt.close(fig)

# Evaluate limited clinical evidence
df = pd.read_csv(
    BASE_DIR / "dataset/processed_test.csv"
)

rng = random.Random(42)
records = []

for row in df.itertuples(index=False):

    evidences = ast.literal_eval(row.EVIDENCES)

    selected = rng.sample(
        evidences,
        min(3, len(evidences))
    )

    records.append(
        build_features(
            row.AGE, row.SEX, selected
        )
    )

X_partial = prepare_matrix(
    encoder.transform(records)
)

evaluate(X_partial, "Three Evidences")

# Save evaluation results
results_df = pd.DataFrame(results)

results_df.to_csv(
    BASE_DIR / "reports/test_evaluation.csv",
    index=False
)

# Visualize performance comparison
ax = (
    results_df.set_index("Scenario") * 100
).plot(
    kind="bar",
    figsize=(11, 6),
    color=["steelblue", "teal", "orange"],
    rot=0
)

ax.set_title("Complete vs Limited Clinical Evidence")
ax.set_ylabel("Score (%)")
ax.set_ylim(0, 110)

for container in ax.containers:
    ax.bar_label(container, fmt="%.1f%%")

plt.tight_layout()

plt.savefig(
    BASE_DIR / "reports/test_comparison.png",
    dpi=200
)

print("\nModel evaluation completed successfully!")

plt.show()