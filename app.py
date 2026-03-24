# ==========================================
# STREAMLIT APP - TEXT EMOTION CLASSIFIER
# ==========================================

import streamlit as st
import pickle
import numpy as np
import re
import base64

# -------- Page Config --------
st.set_page_config(page_title="Emotion Text Classification", layout="centered")


# -------- Background --------
def set_bg():
    with open("image.jpg", "rb") as img_file:
        encoded = base64.b64encode(img_file.read()).decode()

    st.markdown(
        f"""
        <style>

        .stApp {{
            background: url("data:image/jpeg;base64,{encoded}") no-repeat center center fixed;
            background-size: cover;
        }}

        [data-testid="stAppViewContainer"] {{
            background: transparent;
        }}

        [data-testid="stHeader"] {{
            background: transparent;
        }}

        [data-testid="stToolbar"] {{
            background: transparent;
        }}

        </style>
        """,
        unsafe_allow_html=True
    )

set_bg()


# -------- Load Models --------
@st.cache_resource
def load_models():
    with open("model.pkl", "rb") as f:
        pipeline = pickle.load(f)

    with open("label_encoder.pkl", "rb") as f:
        le = pickle.load(f)

    return pipeline, le

pipeline, le = load_models()


# -------- Text Cleaning --------
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text


# -------- UI --------
st.title("Text Emotion Classification")
st.write("Enter a sentence to predict the emotion using Machine Learning.")

user_input = st.text_area("Enter your text here:")


# -------- Prediction --------
if st.button("Predict Emotion"):

    if user_input.strip() == "":
        st.warning("Please enter some text.")

    else:
        # Clean input
        cleaned_input = clean_text(user_input)
        text_lower = cleaned_input

        # -------- Rule-based override --------
        if any(word in text_lower for word in ["quarrel", "fight", "argument"]):
            st.success("Predicted Emotion: **anger**")

        else:
            # Predict using pipeline
            probs = pipeline.predict_proba([cleaned_input])[0]
            confidence = np.max(probs)

            prediction = pipeline.predict([cleaned_input])
            predicted_emotion = le.inverse_transform(prediction)[0]

            # -------- Display result --------
            st.success(f"Predicted Emotion: **{predicted_emotion}**")