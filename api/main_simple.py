from fastapi import FastAPI
import joblib
import os

# Tentukan path ke model dan vectorizer
BASE_DIR = os.path.dirname(os.path.dirname(__file__))  # project-ml/
MODEL_PATH = os.path.join(BASE_DIR, "models", "model.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "models", "tfidf.pkl")

app = FastAPI()

# Load model & vectorizer saat startup
model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)

@app.get("/")
def home():
    return {"message": "API jalan"}

@app.post("/predict")
def predict(text: str):
    X = vectorizer.transform([text])
    hasil = model.predict(X)
    return {"prediction": hasil[0]}