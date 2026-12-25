import requests

API_URL = (
    "https://dailymed.nlm.nih.gov/"
    "dailymed/services/v2/spls.json"
)


def search_medicine(medicine_name):

    name = medicine_name.strip()

    if not name or len(name) > 100:
        return {
            "status": "INVALID_INPUT",
            "results": []
        }

    try:

        response = requests.get(
            API_URL,
            params={
                "drug_name": name,
                "name_type": "both",
                "pagesize": 5
            },
            timeout=15
        )

        response.raise_for_status()

        data = response.json().get("data", [])

        results = []

        for item in data:

            setid = item.get("setid")

            if not setid:
                continue

            results.append({
                "medicine": item.get("title"),
                "published_date": item.get("published_date"),
                "source": "DailyMed",
                "url": (
                    "https://dailymed.nlm.nih.gov/"
                    f"dailymed/drugInfo.cfm?setid={setid}"
                )
            })

        return {
            "status": "FOUND" if results else "NOT_FOUND",
            "results": results
        }

    except (requests.RequestException, ValueError):

        return {
            "status": "SERVICE_UNAVAILABLE",
            "results": []
        }


# Test API connection
if __name__ == "__main__":

    result = search_medicine("Cetirizine")

    print("\n--- MEDICATION SEARCH ---")
    print("Status:", result["status"])

    for item in result["results"]:

        print("\nMedicine:", item["medicine"])
        print("Published:", item["published_date"])
        print("Source:", item["source"])
        print("URL:", item["url"])