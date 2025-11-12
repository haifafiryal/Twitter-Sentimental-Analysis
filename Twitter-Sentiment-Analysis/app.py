from flask import Flask, render_template, request
import google.generativeai as genai
import re
import os

# -----------------------------
# Flask app
# -----------------------------
app = Flask(__name__)

# -----------------------------
# Configure Google AI Studio
# -----------------------------
# Replace with your actual API key
GOOGLE_API_KEY = os.environ.get('GOOGLE_API_KEY', 'AIzaSyAN7vTZmgCeMg-g91iIzovCFDmVheIZzSs')
genai.configure(api_key=GOOGLE_API_KEY)
model = genai.GenerativeModel('models/gemini-pro-latest')

# -----------------------------
# Text cleaning function
# -----------------------------
def clean_text(text):
    text = re.sub(r'[^a-zA-Z\s]', ' ', str(text))  # remove special characters
    text = text.lower()
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# -----------------------------
# Routes
# -----------------------------
@app.route('/')
def home():
    return render_template('index.html', prediction="")

@app.route('/predict', methods=['POST'])
def predict():
    text = request.form['tweet']
    cleaned_text = clean_text(text)

    prompt = f"""
    Analyze the sentiment of the following text and determine if it is toxic.
    Provide the output in the following format:
    Sentiment: [Positive, Negative, Neutral]
    Toxic: [Yes, No]

    Text: "{cleaned_text}"
    """

    try:
        response = model.generate_content(prompt)
        
        # Parsing the response
        response_text = response.text.strip()
        sentiment_match = re.search(r"Sentiment: (\w+)", response_text)
        toxic_match = re.search(r"Toxic: (\w+)", response_text)

        sentiment = sentiment_match.group(1) if sentiment_match else "Unknown"
        is_toxic = toxic_match.group(1) if toxic_match else "Unknown"

        # Map sentiment to 0, 1, -1
        if sentiment.lower() == 'positive':
            sentiment_score = 1
        elif sentiment.lower() == 'negative':
            sentiment_score = -1
        else:
            sentiment_score = 0
        
        result = f"Sentiment: {sentiment} ({sentiment_score}), Toxic: {is_toxic}"

    except Exception as e:
        result = f"An error occurred: {e}"

    return render_template('index.html', prediction=result, text=text)

# -----------------------------
# Run the app
# -----------------------------
if __name__ == "__main__":
    app.run(debug=True)