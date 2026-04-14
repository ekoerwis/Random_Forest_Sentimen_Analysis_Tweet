import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer

from data_preprocessing import preprocess_text_gabungan

# ========================
# PATH SETUP
# ========================
BASE_DIR = os.path.dirname(os.path.dirname(__file__))

DATA_PATH = os.path.join(BASE_DIR, 'data/raw/tweet.csv')
MODEL_PATH = os.path.join(BASE_DIR, 'models/model.pkl')
TFIDF_PATH = os.path.join(BASE_DIR, 'models/tfidf.pkl')

# ========================
# LOAD DATA
# ========================
df = pd.read_csv(DATA_PATH)

# pastikan kolom sesuai dataset kamu
TEXT_COLUMN = 'tweet'
LABEL_COLUMN = 'sentimen'

# ========================
# PREPROCESSING
# ========================
print("Preprocessing...")

df['clean_text'] = df[TEXT_COLUMN].apply(preprocess_text_gabungan)

# ========================
# SPLIT DATA
# ========================
X = df['clean_text']
y = df[LABEL_COLUMN]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ========================
# TF-IDF
# ========================
print("TF-IDF...")

tfidf = TfidfVectorizer(
    max_features=2000,
    ngram_range=(1,3),
    min_df=2,
    max_df=0.9,
    sublinear_tf=False
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# ========================
# MODEL + GRID SEARCH
# ========================
print("Training model (GridSearch)...")

rf = RandomForestClassifier(random_state=42)

param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [10, 20, None],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2],
    'max_features': ['sqrt', 'log2']
}

grid_rf = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    cv=5,
    scoring='f1_weighted',
    n_jobs=-1,
    verbose=1
)

grid_rf.fit(X_train_tfidf, y_train)

# ========================
# HASIL
# ========================
print("Best Params:", grid_rf.best_params_)

# ========================
# SAVE MODEL & TF-IDF
# ========================
print("Saving model...")

joblib.dump(grid_rf.best_estimator_, MODEL_PATH)
joblib.dump(tfidf, TFIDF_PATH)

print("Model & TF-IDF saved!")