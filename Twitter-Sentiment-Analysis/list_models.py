
import google.generativeai as genai
import os

try:
    # It's safer to get the key from the environment, but using the one from app.py as a fallback
    api_key = os.environ.get('GOOGLE_API_KEY', 'AIzaSyAN7vTZmgCeMg-g91iIzovCFDmVheIZzSs')
    genai.configure(api_key=api_key)

    print("Available models:")
    for m in genai.list_models():
        if 'generateContent' in m.supported_generation_methods:
            print(m.name)
except Exception as e:
    print(f"An error occurred while trying to list models: {e}")
