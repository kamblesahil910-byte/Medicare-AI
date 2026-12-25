import ast
import random
import pandas as pd
import streamlit as st
import plotly.express as px

from pathlib import Path

from modules.medical_chatbot import generate_response
from modules.disease_prediction import (
    predict_synthetic_case,
    describe_evidence
)
from modules.overdose_detection import assess_medication
from modules.medicine_lookup import search_medicine

BASE_DIR = Path(__file__).parent

st.set_page_config(
    page_title="Medicare AI",
    page_icon="🩺",
    layout="wide"
)

# Sidebar
st.sidebar.title("🩺 Medicare AI")

st.sidebar.caption(
    "AI-Powered Medical Assistant"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Medical Chatbot",
        "Disease Prediction",
        "Medication Safety",
        "Medication Lookup",
        "Model Performance"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("**Powered by**")

st.sidebar.write("• Llama 3.2")
st.sidebar.write("• Logistic Regression")
st.sidebar.write("• RAG")
st.sidebar.write("• DailyMed API")

st.sidebar.caption("Developed by Sahil Kamble")

st.warning(
    "Educational research prototype. "
    "Not for medical diagnosis or treatment. "
    "Do not enter personal medical information."
)

st.caption(
    "Emergency assistance in India: 112 | "
    "AIIMS Poison Information Centre: 1800 116 117"
)


# CHATBOT PAGE

if page == "Medical Chatbot":

    st.title("AI Medical Chatbot")

    st.caption(
        "Ask general medical education questions "
        "using our verified knowledge base."
    )

    if "messages" not in st.session_state:

        st.session_state.messages = [
            {
                "role": "assistant",
                "answer": (
                    "Hello! I am Medicare AI. "
                    "How can I help you learn about "
                    "medical topics today?"
                ),
                "sources": [],
                "mode": "Conversation"
            }
        ]

    if st.sidebar.button("Clear Chat"):

        st.session_state.messages = []
        st.rerun()

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.write(message["answer"])

            for source in message.get("sources", []):

                st.markdown(
                    f"[{source['name']}]({source['url']})"
                )

            if message["role"] == "assistant":
                st.caption(message.get("mode", ""))

    prompt = st.chat_input(
        "Ask a general medical education question..."
    )

    if prompt:

        st.session_state.messages.append({
            "role": "user",
            "answer": prompt
        })

        with st.chat_message("user"):
            st.write(prompt)

        with st.chat_message("assistant"):

            with st.spinner("Searching medical knowledge..."):

                result = generate_response(prompt)

            st.write(result["answer"])

            for source in result["sources"]:

                st.markdown(
                    f"[{source['name']}]({source['url']})"
                )

            st.caption(result["mode"])

        st.session_state.messages.append({
            "role": "assistant",
            **result
        })


# DISEASE PREDICTION PAGE

elif page == "Disease Prediction":

    st.title("Disease Prediction Engine")

    st.info(
        "Demonstration using synthetic DDXPlus "
        "patient records only."
    )

    @st.cache_data
    def load_cases():

        return pd.read_csv(
            BASE_DIR / "dataset/processed_validate.csv",
            nrows=500
        )

    cases = load_cases()

    case_id = st.number_input(
        "Select Synthetic Patient",
        min_value=1,
        max_value=len(cases),
        value=1,
        step=1
    )

    patient = cases.iloc[int(case_id) - 1]

    evidences = ast.literal_eval(
        patient["EVIDENCES"]
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Age", int(patient["AGE"]))
    col2.metric("Sex", patient["SEX"])
    col3.metric("Available Evidence", len(evidences))

    if len(evidences) > 3:

        count = st.slider(
            "Number of clinical evidences",
            min_value=3,
            max_value=len(evidences),
            value=len(evidences)
        )

    else:
        count = len(evidences)

    if count < len(evidences):

        selected = random.Random(
            int(case_id)
        ).sample(evidences, count)

    else:
        selected = evidences

    with st.expander("View Clinical Evidence"):

        for evidence in selected:

            st.write(
                "• " + describe_evidence(evidence)
            )

    if st.button("Run Disease Prediction", type="primary"):

        predictions = predict_synthetic_case(
            patient["AGE"],
            patient["SEX"],
            selected
        )

        if predictions:

            st.subheader("Top Model Predictions")

            for result in predictions:

                st.write(
                    f"{result['rank']}. "
                    f"{result['disease']}"
                )

            st.info(
                "Dataset reference disease: "
                + patient["PATHOLOGY"]
            )

        else:
            st.warning("Insufficient supported evidence.")

        st.caption("Research result, not a diagnosis.")


# MEDICATION SAFETY PAGE

elif page == "Medication Safety":

    st.title("Overdose Safety Screening")

    st.info(
        "Test the safety engine using fictional "
        "medication scenarios."
    )

    with st.form("safety_form"):

        col1, col2 = st.columns(2)

        taken = col1.text_input(
            "Reported amount"
        )

        instructed = col2.text_input(
            "Amount directed by fictional instructions"
        )

        same_basis = st.checkbox(
            "Both amounts use the same unit, "
            "formulation and time period."
        )

        suspected = st.checkbox(
            "Suspected overdose"
        )

        duplicate = st.checkbox(
            "Possible duplicate active ingredient"
        )

        emergency = st.checkbox(
            "Emergency warning signs"
        )

        submitted = st.form_submit_button(
            "Check Medication Safety"
        )

    if submitted:

        result = assess_medication(
            medicine="Fictional Medication",
            taken_amount=taken,
            instructed_amount=instructed,
            same_unit_and_period=same_basis,
            suspected_overdose=suspected,
            possible_duplicate=duplicate,
            emergency_signs=emergency
        )

        st.subheader(result["status"])

        if result["status"] in [
            "EMERGENCY",
            "POSSIBLE_OVERDOSE",
            "URGENT_REVIEW"
        ]:

            st.error(result["message"])

        else:
            st.warning(result["message"])


# MEDICATION LOOKUP PAGE

elif page == "Medication Lookup":

    st.title("Medication Information")

    st.caption(
        "Search US medication labels through DailyMed. "
        "Only enter a medication name."
    )

    medicine = st.text_input(
        "Medication Name",
        placeholder="Example: Cetirizine"
    )

    if st.button("Search Medication"):

        with st.spinner("Searching DailyMed..."):

            result = search_medicine(medicine)

        if result["status"] == "FOUND":

            for item in result["results"]:

                with st.container(border=True):

                    st.markdown(
                        f"**{item['medicine']}**"
                    )

                    st.write(
                        "Published:",
                        item["published_date"]
                    )

                    st.markdown(
                        f"[View official label]"
                        f"({item['url']})"
                    )

        else:

            st.warning(
                "No verified result available: "
                + result["status"]
            )


# MODEL PERFORMANCE PAGE

elif page == "Model Performance":

    st.title("Machine Learning Performance")

    col1, col2, col3 = st.columns(3)

    col1.metric("Diseases", 49)
    col2.metric("Model Features", 505)
    col3.metric("Independent Test Records", "12,068")

    results = pd.read_csv(
        BASE_DIR / "reports/final_test_results.csv"
    )

    chart_data = results.copy()

    metrics = [
        "Accuracy",
        "Macro F1",
        "Top 3 Accuracy"
    ]

    chart_data[metrics] *= 100

    fig = px.line(
        chart_data,
        x="Evidence Count",
        y=metrics,
        markers=True,
        title="Performance by Evidence Count",
        category_orders={
            "Evidence Count": [
                "3", "5", "10", "15", "Complete"
            ]
        },
        labels={"value": "Score (%)"}
    )

    st.plotly_chart(fig, width="stretch")

    display = chart_data.copy()

    for metric in metrics:

        display[metric] = display[metric].map(
            lambda value: f"{value:.2f}%"
        )

    st.dataframe(
        display,
        hide_index=True
    )

    st.caption(
        "Performance on synthetic research data. "
        "Not evidence of clinical reliability."
    )