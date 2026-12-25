import re
import json
import requests

from modules.rag_engine import retrieve_documents
from modules.overdose_detection import (
    EMERGENCY,
    POISON_HELP
)

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
MODEL = "llama3.2:3b"


def make_result(answer, mode, sources=None):

    return {
        "answer": answer,
        "mode": mode,
        "sources": sources or []
    }


def generate_response(query):

    query = query.strip()
    text = query.lower().replace("’", "'")

    if not query:
        return make_result(
            "Please enter a medical education question.",
            "Conversation"
        )

    emergency_words = [
        "can't breathe",
        "cannot breathe",
        "difficulty breathing",
        "unconscious",
        "unresponsive",
        "seizure",
        "collapsed",
        "not breathing"
    ]

    if any(word in text for word in emergency_words):
        return make_result(
            EMERGENCY,
            "Emergency alert"
        )

    overdose_words = [
        "overdose",
        "too many pills",
        "too many tablets",
        "too much medicine",
        "double dose",
        "extra dose",
        "more than prescribed",
        "wrong medicine",
        "poisoning"
    ]

    if any(word in text for word in overdose_words):
        return make_result(
            POISON_HELP,
            "Safety alert"
        )

    if text in ["hi", "hello", "hey"]:

        return make_result(
            "Hello! Ask me a general medical "
            "education question.",
            "Conversation"
        )

    if re.search(
        r"\b(i|my|me|myself|we|our)\b", text
    ):

        return make_result(
            "I provide general medical education, "
            "not personal diagnosis or treatment. "
            "Please consult a healthcare professional.",
            "Safety restriction"
        )

    documents = retrieve_documents(query)

    if not documents:

        return make_result(
            "I do not have sufficient verified "
            "information about this topic.",
            "Insufficient information"
        )

    context = "\n\n".join(
        f"{i + 1}. {doc['title']}: {doc['text']}"
        for i, doc in enumerate(documents)
    )

    schema = {
        "type": "object",
        "properties": {
            "choice": {
                "type": "integer",
                "enum": list(
                    range(1, len(documents) + 1)
                )
            }
        },
        "required": ["choice"]
    }

    selected = documents[0]
    mode = "Retrieval fallback"

    try:

        with requests.Session() as session:

            session.trust_env = False

            response = session.post(
                OLLAMA_URL,
                json={
                    "model": MODEL,
                    "stream": False,
                    "format": schema,
                    "messages": [
                        {
                            "role": "system",
                            "content": (
                                "Select the reference that "
                                "best matches the question. "
                                "Return JSON containing "
                                "the reference number in "
                                "the choice field."
                            )
                        },
                        {
                            "role": "user",
                            "content": (
                                f"References:\n{context}"
                                f"\n\nQuestion: {query}"
                            )
                        }
                    ],
                    "options": {
                        "temperature": 0,
                        "num_predict": 64
                    }
                },
                timeout=180
            )

            response.raise_for_status()

            content = response.json()[
                "message"
            ]["content"]

            choice = json.loads(content)["choice"]

            if (
                type(choice) is int
                and 1 <= choice <= len(documents)
            ):

                selected = documents[choice - 1]
                mode = "Llama-assisted retrieval"

                print("Ollama connection successful!")

    except (
        requests.RequestException,
        ValueError,
        KeyError,
        TypeError
    ) as error:

        print("Ollama error:", error)

    return make_result(
        selected["text"],
        mode,
        [
            {
                "name": selected["source"],
                "url": selected["url"]
            }
        ]
    )


if __name__ == "__main__":

    result = generate_response(
        "Do antibiotics work against viral infections?"
    )

    print("\n--- MEDICAL CHATBOT RESPONSE ---")
    print(result["answer"])

    print("\nAI Mode:", result["mode"])

    for source in result["sources"]:

        print("Source:", source["name"])
        print("URL:", source["url"])