# Membuat FastAPI dengan POST JSON
#
#
from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import os

# Model request JSON
class PredictRequest(BaseModel):
    text: str

# Tentukan path model & vectorizer
BASE_DIR = os.path.dirname(os.path.dirname(__file__))  # project-ml/
MODEL_PATH = os.path.join(BASE_DIR, "models", "model.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "models", "tfidf.pkl")

# Inisialisasi FastAPI
app = FastAPI(title="ML Prediction API")

# Load model & vectorizer saat startup
model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)

# Endpoint home
@app.get("/")
def home():
    return {"message": "API jalan"}

# Endpoint predict (POST JSON)
@app.post("/predict")
def predict(request: PredictRequest):
    teks = request.text
    X = vectorizer.transform([teks])
    hasil = model.predict(X)
    return {"prediction": hasil[0]}

# Endpoint predict (GET JSON)
@app.get("/predict")
def predict_get(text: str):
    # teks = request.text
    X = vectorizer.transform([text])
    hasil = model.predict(X)
    return {"prediction": hasil[0]}