import joblib
from data_preprocessing import preprocess_text_gabungan

# load model & tfidf
model = joblib.load('models/model.pkl')
tfidf = joblib.load('models/tfidf.pkl')

# input text
text = "pelayanan bpk sangat tidak baik"

# preprocessing
clean = preprocess_text_gabungan(text)

# ubah ke TF-IDF
X = tfidf.transform([clean])

# predict
pred = model.predict(X)

print("Text:", text)
print("Clean:", clean)
print("Prediction:", pred)