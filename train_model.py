import pickle
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer

# Sample preprocessed data for demonstration (replace with actual preprocessed data)
X_train = ["text1", "text2", "text3"]  # Replace with your feature data (preprocessed text)
y_train = [0, 1, 0]  # Replace with your labels (0 for Fake, 1 for Real)

# Initialize the TfidfVectorizer and LogisticRegression model
vectorizer = TfidfVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)

logistic_model = LogisticRegression()
logistic_model.fit(X_train_vec, y_train)

# Save the trained model and vectorizer using pickle
with open("models/logistic_model.pkl", "wb") as f:
    pickle.dump(logistic_model, f)

with open("models/tfidf_vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("Model and vectorizer saved successfully!")