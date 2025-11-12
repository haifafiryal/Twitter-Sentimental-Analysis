# twitter_sentiments.py

import pandas as pd
import numpy as np
import re
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, f1_score
import pickle

# Download NLTK stopwords (not used, safe)
nltk.download('stopwords')

# File paths
TRAIN_CSV = "train_tweet.csv"
TEST_CSV = "test_tweets.csv"
MODEL_FILE = "model.pkl"
VECTORIZER_FILE = "vectorizer.pkl"
SCALER_FILE = "scaler.pkl"

# -----------------------------
# Load data
# -----------------------------
train = pd.read_csv(TRAIN_CSV, encoding='latin-1')
test = pd.read_csv(TEST_CSV, encoding='latin-1')

# Ensure columns
train.columns = ['id', 'label', 'tweet']
test.columns = ['id', 'tweet']

print(f"Train shape: {train.shape}, Test shape: {test.shape}")
print(train.head())

# -----------------------------
# Clean tweets
# -----------------------------
def clean_text(text_list):
    cleaned = []
    for text in text_list:
        # Remove special characters except spaces
        text = re.sub(r'[^a-zA-Z\s]', ' ', str(text))
        # Lowercase
        text = text.lower()
        # Collapse multiple spaces
        text = re.sub(r'\s+', ' ', text).strip()
        cleaned.append(text)
    return cleaned

train_corpus = clean_text(train['tweet'])
test_corpus = clean_text(test['tweet'])

# -----------------------------
# TF-IDF Vectorization
# -----------------------------
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
X = vectorizer.fit_transform(train_corpus)
y = train['label'].values
X_test = vectorizer.transform(test_corpus)

# -----------------------------
# Train/Validation Split
# -----------------------------
X_train, X_valid, y_train, y_valid = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# -----------------------------
# Standardization
# -----------------------------
scaler = StandardScaler(with_mean=False)
X_train_scaled = scaler.fit_transform(X_train)
X_valid_scaled = scaler.transform(X_valid)
X_test_scaled = scaler.transform(X_test)

# -----------------------------
# RandomForest with class balancing
# -----------------------------
model = RandomForestClassifier(
    n_estimators=300, 
    random_state=42, 
    class_weight='balanced'
)
model.fit(X_train_scaled, y_train)

# -----------------------------
# Evaluation
# -----------------------------
y_pred = model.predict(X_valid_scaled)
print("RandomForestClassifier Evaluation")
print("Training Accuracy:", model.score(X_train_scaled, y_train))
print("Validation Accuracy:", model.score(X_valid_scaled, y_valid))
print("F1 Score:", f1_score(y_valid, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_valid, y_pred))

# -----------------------------
# Save model, vectorizer, scaler
# -----------------------------
with open(MODEL_FILE, 'wb') as f:
    pickle.dump(model, f)

with open(VECTORIZER_FILE, 'wb') as f:
    pickle.dump(vectorizer, f)

with open(SCALER_FILE, 'wb') as f:
    pickle.dump(scaler, f)

print(" Model, vectorizer, and scaler saved successfully!")
