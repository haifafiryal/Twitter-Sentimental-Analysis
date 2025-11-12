import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import pickle

# Load training data
train = pd.read_csv(r"C:\Users\Haifa Firyal\OneDrive\Desktop\Twitter-Sentiment-Analysis\Twitter-Sentiment-Analysis\train_tweet.csv")
train.columns = ['id', 'label', 'tweet']

# Clean text (keep toxic words intact)
def clean_text(text_list):
    cleaned = []
    for text in text_list:
        text = re.sub(r'[^a-zA-Z\s]', ' ', str(text))
        text = text.lower()
        text = re.sub(r'\s+', ' ', text).strip()
        cleaned.append(text)
    return cleaned

train_corpus = clean_text(train['tweet'])

# TF-IDF Vectorizer with ngrams
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
X = vectorizer.fit_transform(train_corpus)
y = train['label'].values

# Train/Validation Split
X_train, X_valid, y_train, y_valid = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

# Standardization
scaler = StandardScaler(with_mean=False)
X_train_scaled = scaler.fit_transform(X_train)
X_valid_scaled = scaler.transform(X_valid)

# Train RandomForest with class balancing
model = RandomForestClassifier(n_estimators=300, random_state=42, class_weight='balanced')
model.fit(X_train_scaled, y_train)

# Save model, vectorizer, scaler
with open(r"C:\Users\Haifa Firyal\OneDrive\Desktop\Twitter-Sentiment-Analysis\Twitter-Sentiment-Analysis\model.pkl", "wb") as f:
    pickle.dump(model, f)

with open(r"C:\Users\Haifa Firyal\OneDrive\Desktop\Twitter-Sentiment-Analysis\Twitter-Sentiment-Analysis\vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

with open(r"C:\Users\Haifa Firyal\OneDrive\Desktop\Twitter-Sentiment-Analysis\Twitter-Sentiment-Analysis\scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print(" Model, vectorizer, and scaler saved successfully!")
