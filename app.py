import streamlit as st
import pickle
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from textblob import TextBlob
import pandas as pd
import os

# ======== Helper Functions ========
def clean_text(text):
    return text.lower()

def get_sentiment(text):
    return TextBlob(text).sentiment.polarity

# ======== Load Models ========
with open("models/logistic_model.pkl", "rb") as f:
    logistic_model = pickle.load(f)

with open("models/tfidf_vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

with open("models/tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

lstm_model = load_model("models/lstm_model.h5")

# ======== Prediction Functions ========
def predict_ml(text):
    processed = clean_text(text)
    vectorized = vectorizer.transform([processed])
    pred = logistic_model.predict(vectorized)[0]
    prob = logistic_model.predict_proba(vectorized)[0].max()
    return "Real" if pred == 1 else "Fake", prob

def predict_lstm(text):
    processed = clean_text(text)
    seq = tokenizer.texts_to_sequences([processed])
    padded = pad_sequences(seq, maxlen=300)
    pred = lstm_model.predict(padded)[0][0]
    label = "Real" if pred > 0.5 else "Fake"
    return label, pred if pred > 0.5 else 1 - pred

# ======== Streamlit UI ========
st.set_page_config(page_title="Fake News Detector", layout="centered")
st.title("📰 Fake News Detection App")
st.markdown("Detect whether a news article is **Fake** or **Real** using ML and Deep Learning.")

user_input = st.text_area("📝 Enter News Text:", height=200)

# Initialize session state for storing predictions
if "ml_pred" not in st.session_state:
    st.session_state.ml_pred = None
    st.session_state.lstm_pred = None

if st.button("🔍 Predict"):
    if not user_input.strip():
        st.warning("Please enter some news text first.")
    else:
        ml_pred, ml_conf = predict_ml(user_input)
        lstm_pred, lstm_conf = predict_lstm(user_input)
        sentiment = get_sentiment(user_input)

        # Store in session state
        st.session_state.ml_pred = ml_pred
        st.session_state.lstm_pred = lstm_pred
        st.session_state.input = user_input

        st.subheader("🔎 Model Predictions")
        st.write(f"**Logistic Regression (ML):** {ml_pred} (Confidence: {ml_conf*100:.2f}%)")
        st.write(f"**LSTM (Deep Learning):** {lstm_pred} (Confidence: {lstm_conf*100:.2f}%)")

        if ml_pred == lstm_pred:
            st.success(f"✅ Final Prediction: **{ml_pred}** news")
        else:
            st.warning("⚠️ The models disagree.")
            st.info(f"Consider verifying manually. ML: {ml_pred}, LSTM: {lstm_pred}")

        st.subheader("📈 Sentiment Analysis")
        st.write(f"TextBlob Polarity Score: `{sentiment:.2f}`")

# ======== Feedback System ========
st.sidebar.header("📬 Feedback")
feedback = st.sidebar.radio("Was this prediction correct?", ["Yes", "No"])
if st.sidebar.button("Submit Feedback"):
    if st.session_state.ml_pred is None or st.session_state.lstm_pred is None:
        st.sidebar.error("❌ Please make a prediction first before submitting feedback.")
    else:
        feedback_data = pd.DataFrame([[st.session_state.input, st.session_state.ml_pred,
                                       st.session_state.lstm_pred, feedback]],
                                     columns=["Text", "ML_Pred", "LSTM_Pred", "Feedback"])

        os.makedirs("data", exist_ok=True)
        feedback_path = "data/feedback.csv"
        if not os.path.exists(feedback_path):
            feedback_data.to_csv(feedback_path, index=False)
        else:
            feedback_data.to_csv(feedback_path, mode='a', index=False, header=False)

        st.sidebar.success("✅ Thank you for your feedback!")


