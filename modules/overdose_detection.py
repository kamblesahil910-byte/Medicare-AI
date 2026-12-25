import math

EMERGENCY = (
    "Seek emergency medical assistance immediately. "
    "In India, call 112."
)

POISON_HELP = (
    "Seek immediate medical assessment. "
    "In India, contact AIIMS National Poisons "
    "Information Centre: 1800 116 117. "
    "Do not wait for symptoms or induce vomiting."
)


def assess_medication(
    medicine,
    taken_amount=None,
    instructed_amount=None,
    same_unit_and_period=False,
    suspected_overdose=False,
    possible_duplicate=False,
    emergency_signs=False
):

    # Emergency conditions take priority
    if emergency_signs:
        return {
            "status": "EMERGENCY",
            "message": EMERGENCY
        }

    # Reported or suspected overdose
    if suspected_overdose or possible_duplicate:
        return {
            "status": "URGENT_REVIEW",
            "message": POISON_HELP
        }

    # Check for missing or incompatible information
    if not medicine or not same_unit_and_period:
        return {
            "status": "UNABLE_TO_ASSESS",
            "message": (
                "Medication information is incomplete. "
                "If incorrect intake is possible, "
                + POISON_HELP
            )
        }

    try:
        taken = float(taken_amount)
        instructed = float(instructed_amount)

        if (
            not math.isfinite(taken)
            or not math.isfinite(instructed)
            or taken < 0
            or instructed <= 0
        ):
            raise ValueError

    except (TypeError, ValueError):
        return {
            "status": "UNABLE_TO_ASSESS",
            "message": (
                "Missing or invalid medication information. "
                + POISON_HELP
            )
        }

    # Compare reported intake with supplied instructions
    if taken > instructed:
        return {
            "status": "POSSIBLE_OVERDOSE",
            "message": POISON_HELP
        }

    return {
        "status": "NO_EXCESS_REPORTED",
        "message": (
            "No excess was identified from the supplied "
            "comparison. This does not establish safety "
            "or rule out overdose. Consult a pharmacist "
            "or healthcare professional if uncertain."
        )
    }


# Test with fictional medication instructions
if __name__ == "__main__":

    result = assess_medication(
        medicine="Fictional Medicine A",
        taken_amount=2,
        instructed_amount=1,
        same_unit_and_period=True
    )

    print("\n--- MEDICATION SAFETY RESULT ---")
    print("Status:", result["status"])
    print("Message:", result["message"])