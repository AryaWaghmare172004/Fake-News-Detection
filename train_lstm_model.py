import pandas as pd
import numpy as np
import joblib
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import train_test_split
from text_utils import preprocess_text

df = pd.read_csv("data/fake_and_real_news_dataset.csv")
df['text'] = df['text'].apply(preprocess_text)
df['label'] = df['label'].map({'Fake': 0, 'True': 1})

tokenizer = Tokenizer(num_words=5000, oov_token='<OOV>')
tokenizer.fit_on_texts(df['text'])
sequences = tokenizer.texts_to_sequences(df['text'])
padded = pad_sequences(sequences, maxlen=300)

X_train, X_test, y_train, y_test = train_test_split(padded, df['label'], test_size=0.2, random_state=42)

model = Sequential([
    Embedding(5000, 64, input_length=300),
    LSTM(64),
    Dropout(0.5),
    Dense(1, activation='sigmoid')
])
model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
model.fit(X_train, y_train, epochs=3, batch_size=64)

model.save("models/lstm_model.h5")
joblib.dump(tokenizer, "models/tokenizer.pkl")
print("LSTM model and tokenizer saved.")