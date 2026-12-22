import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# -------------------------------------------------
# Page configuration
# -------------------------------------------------
st.set_page_config(
    page_title="AI Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

st.title("💳 AI Credit Card Fraud Detection System")
st.write(
    "Enter the transaction details below. The trained Decision Tree model "
    "will classify the transaction as normal or potentially fraudulent."
)

# -------------------------------------------------
# Load the trained model and scaler
# Keep these files in the same folder as app.py.
# -------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "fraud_detection_model.pkl"
SCALER_PATH = BASE_DIR / "fraud_scaler.pkl"

@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler

if not MODEL_PATH.exists() or not SCALER_PATH.exists():
    st.error(
        "Model files are missing. Add 'fraud_detection_model.pkl' and "
        "'fraud_scaler.pkl' to the GitHub repository in the same folder as app.py."
    )
    st.stop()

try:
    model, scaler = load_artifacts()
except Exception as error:
    st.error(f"Could not load the model files: {error}")
    st.stop()

# Feature order used in the notebook:
# Time, V1 to V28, Amount (30 input features)
FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]

st.subheader("Transaction details")
st.caption("Enter all 30 feature values. Use 0 if you do not have a value.")

with st.form("fraud_prediction_form"):
    values = {}

    st.markdown("**Transaction information**")
    col1, col2 = st.columns(2)

    with col1:
        values["Time"] = st.number_input(
            "Time", value=0.0, help="Seconds elapsed from the first transaction in the dataset."
        )

    with col2:
        values["Amount"] = st.number_input(
            "Amount", min_value=0.0, value=0.0, help="Transaction amount."
        )

    st.markdown("**Anonymized transaction features (V1–V28)**")
    for start in range(1, 29, 4):
        cols = st.columns(4)
        for offset, col in enumerate(cols):
            feature_number = start + offset
            if feature_number <= 28:
                feature_name = f"V{feature_number}"
                with col:
                    values[feature_name] = st.number_input(
                        feature_name, value=0.0, key=feature_name
                    )

    submitted = st.form_submit_button("Check Transaction")

if submitted:
    try:
        input_df = pd.DataFrame(
            [[values[feature] for feature in FEATURES]],
            columns=FEATURES
        )

        # Apply the same fitted scaler saved during model training.
        scaled_input = scaler.transform(input_df)
        prediction = int(model.predict(scaled_input)[0])

        st.divider()
        st.subheader("Prediction result")

        if prediction == 0:
            st.success("Normal transaction predicted.")
        else:
            st.error("Potentially fraudulent transaction predicted.")

        st.info(
            "This is a machine-learning prediction, not a guarantee. "
            "Do not use this result as the only basis for a financial decision."
        )

    except Exception as error:
        st.error(f"Prediction failed: {error}")
