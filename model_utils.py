import joblib
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

def load_model_and_vectorizer():
    model = joblib.load("models/logistic_model.pkl")
    vectorizer = joblib.load("models/tfidf_vectorizer.pkl")
    return model, vectorizer

def predict_news(text, model, vectorizer):
    vec = vectorizer.transform([text])
    return model.predict(vec)[0]

def predict_lstm(text):
    model = tf.keras.models.load_model("models/lstm_model.h5")
    tokenizer = joblib.load("models/tokenizer.pkl")
    seq = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(seq, maxlen=300)
    pred = model.predict(padded)[0][0]
    return int(pred > 0.5)