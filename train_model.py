import time
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from scipy.sparse import csr_matrix

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    top_k_accuracy_score
)

# Project paths
BASE_DIR = Path(__file__).parent
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

MODELS_DIR.mkdir(exist_ok=True)
REPORTS_DIR.mkdir(exist_ok=True)

# Fix sparse matrix compatibility
def prepare_matrix(matrix):

    matrix = csr_matrix(
        matrix,
        dtype=np.float32,
        copy=True
    )

    matrix.indices = matrix.indices.astype(np.int32)
    matrix.indptr = matrix.indptr.astype(np.int32)

    matrix.sort_indices()

    return matrix


def main():

    print("Loading dataset...", flush=True)

    data = joblib.load(
        BASE_DIR / "dataset/ml_features.joblib"
    )

    X_train = prepare_matrix(data["X_train"])
    y_train = data["y_train"]

    X_val = prepare_matrix(data["X_validate"])
    y_val = data["y_validate"]

    print("Training records:", X_train.shape[0])
    print("Validation records:", X_val.shape[0])
    print("Total features:", X_train.shape[1])

    # Define machine learning models
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=500,
            class_weight="balanced"
        ),

        "Decision Tree": DecisionTreeClassifier(
            max_depth=25,
            random_state=42,
            class_weight="balanced"
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=30,
            random_state=42,
            class_weight="balanced",
            n_jobs=2
        ),

        "Naive Bayes": MultinomialNB()
    }

    results = []
    best_score = -1
    best_name = None
    best_model = None

    # Train and evaluate models
    for name, model in models.items():

        print("\n" + "=" * 50)
        print(f"Training {name}...", flush=True)

        start = time.perf_counter()

        model.fit(X_train, y_train)

        predictions = model.predict(X_val)
        probabilities = model.predict_proba(X_val)

        accuracy = accuracy_score(y_val, predictions)

        precision = precision_score(
            y_val,
            predictions,
            average="macro",
            zero_division=0
        )

        recall = recall_score(
            y_val,
            predictions,
            average="macro",
            zero_division=0
        )

        f1 = f1_score(
            y_val,
            predictions,
            average="macro",
            zero_division=0
        )

        top3 = top_k_accuracy_score(
            y_val,
            probabilities,
            k=3,
            labels=model.classes_
        )

        elapsed = time.perf_counter() - start

        results.append({
            "Model": name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1 Score": f1,
            "Top 3 Accuracy": top3,
            "Time (seconds)": elapsed
        })

        print(f"Accuracy: {accuracy:.2%}")
        print(f"Precision: {precision:.2%}")
        print(f"Recall: {recall:.2%}")
        print(f"F1 Score: {f1:.2%}")
        print(f"Top 3 Accuracy: {top3:.2%}")
        print(f"Time: {elapsed:.2f} seconds")

        if f1 > best_score:
            best_score = f1
            best_name = name
            best_model = model

    # Save the best model
    joblib.dump(
        best_model,
        MODELS_DIR / "disease_model.joblib"
    )

    # Save model comparison
    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "F1 Score",
        ascending=False
    )

    results_df.to_csv(
        REPORTS_DIR / "model_comparison.csv",
        index=False
    )

    print("\n" + "=" * 50)
    print("MODEL COMPARISON")
    print("=" * 50)

    print(results_df.to_string(index=False))

    print("\nBest Model:", best_name)
    print(f"Best Macro F1 Score: {best_score:.2%}")

    print("\nModel saved successfully!")
    print("Model training completed successfully!")


if __name__ == "__main__":
    main()