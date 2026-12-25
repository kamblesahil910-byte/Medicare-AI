import ast
import json
import joblib
import numpy as np
import pandas as pd

from functools import lru_cache
from pathlib import Path
from feature_engineering import build_features

BASE_DIR = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=1)
def load_model():

    model = joblib.load(
        BASE_DIR / "models/robust_model.joblib"
    )

    encoder = joblib.load(
        BASE_DIR / "models/feature_encoder.joblib"
    )

    return model, encoder


@lru_cache(maxsize=1)
def load_evidences():

    with open(
        BASE_DIR / "dataset/release_evidences.json",
        encoding="utf-8"
    ) as file:

        data = json.load(file)

    return {
        item.get("name", key): item
        for key, item in data.items()
    }


def describe_evidence(token):

    code, _, value = token.partition("_@_")

    evidence = load_evidences().get(code, {})

    question = evidence.get("question_en", code)

    if value:

        meaning = evidence.get(
            "value_meaning", {}
        ).get(value, {})

        answer = meaning.get("en", value)

    else:
        answer = "Yes"

    return f"{question} — {answer}"


def predict_synthetic_case(age, sex, evidences):

    model, encoder = load_model()

    supported = list(dict.fromkeys(
        evidence for evidence in evidences
        if f"evidence:{evidence}" in encoder.vocabulary_
    ))

    if len(supported) < 3:
        return []

    features = build_features(
        age, sex, supported
    )

    X = encoder.transform([features])

    scores = model.predict_proba(X)[0]

    indices = np.argsort(scores)[::-1][:3]

    results = []

    for rank, index in enumerate(indices, start=1):

        results.append({
            "rank": rank,
            "disease": str(model.classes_[index])
        })

    return results


# Test using an existing synthetic patient
if __name__ == "__main__":

    df = pd.read_csv(
        BASE_DIR / "dataset/processed_validate.csv"
    )

    patient = df.iloc[0]

    evidences = ast.literal_eval(
        patient["EVIDENCES"]
    )

    print("\n--- SYNTHETIC PATIENT DETAILS ---")
    print("Age:", patient["AGE"])
    print("Sex:", patient["SEX"])

    print("\nClinical evidence:")

    for evidence in evidences:
        print("-", describe_evidence(evidence))

    results = predict_synthetic_case(
        patient["AGE"],
        patient["SEX"],
        evidences
    )

    print("\n--- MODEL PREDICTIONS ---")

    for result in results:
        print(result["rank"], result["disease"])

    print("\nDataset reference disease:")
    print(patient["PATHOLOGY"])

    print("\nResearch demonstration only.")