import json

from pathlib import Path
from functools import lru_cache

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=1)
def load_knowledge_base():

    file_path = (
        BASE_DIR /
        "knowledge_base/medical_documents.json"
    )

    with open(file_path, encoding="utf-8") as file:

        documents = json.load(file)

    corpus = [
        doc["title"] + " " + doc["text"]
        for doc in documents
    ]

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2)
    )

    matrix = vectorizer.fit_transform(corpus)

    return documents, vectorizer, matrix


def retrieve_documents(query, top_k=2):

    documents, vectorizer, matrix = load_knowledge_base()

    query_vector = vectorizer.transform([query])

    scores = cosine_similarity(
        query_vector, matrix
    )[0]

    indices = scores.argsort()[::-1][:top_k]

    results = []

    for index in indices:

        if scores[index] < 0.15:
            continue

        document = documents[index].copy()

        document["relevance"] = float(scores[index])

        results.append(document)

    return results


# Test knowledge retrieval
if __name__ == "__main__":

    query = "Do antibiotics work against viral infections?"

    results = retrieve_documents(query)

    print("\nQuestion:", query)

    if not results:
        print("No relevant information found.")

    for result in results:

        print("\nTitle:", result["title"])
        print("Information:", result["text"])
        print("Source:", result["source"])
        print("URL:", result["url"])