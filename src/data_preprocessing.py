import re
import emoji
import numpy as np
import pandas as pd
import os
import string

from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

import wordninja

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
KAMUS_PATH = os.path.join(BASE_DIR, 'data/raw/kamuskatabaku.xlsx')

#Inisialisasi Stemmer dan Stopword

factory = StemmerFactory()
stemmer = factory.create_stemmer()

stop_factory = StopWordRemoverFactory()
stopwords = stop_factory.get_stop_words()

#-----------------------------------------------

#path_kamus = '../data/raw/kamuskatabaku.xlsx'
path_kamus = os.path.join(BASE_DIR, 'data/raw/kamuskatabaku.xlsx')

# Load Data
#df_tweet = pd.read_csv(path_dataset)
df_kamus = pd.read_excel(path_kamus)

# Create slang_dict from df_kamus (already loaded in OYUecKFWvyPN)
slang_dict = dict(zip(df_kamus['slang'], df_kamus['formal']))

# Setup Stopwords (Mengecualikan kata Negasi agar sentimen tidak hilang)
factory = StopWordRemoverFactory()
isi_stopwords = factory.get_stop_words()
kata_negasi = ['tidak', 'bukan', 'kurang', 'belum', 'tak', 'ga', 'gak', 'jangan']
final_stopwords = [word for word in isi_stopwords if word not in kata_negasi]

def wordninja_processing(text):
    if not isinstance(text, str): return ""

    # Tangani BPK sebelum lowercase agar tidak tertukar
    # BPK (Uppercase) -> Instansi
    text = re.sub(r'\bBPK\b', 'Badan Pemeriksa Keuangan', text)
    # bpk/Bpk (Mixed/Lower) -> bapak
    text = re.sub(r'\b[Bb]pk\b', 'bapak', text)

    # Normalisasi kata ulang (jalan2 -> jalan-jalan)
    text = re.sub(r'\b(\w+)2\b', r'\1-\1', text)

    # Lowercase setelah BPK ditangani
    text = text.lower()

    # Emoji Handling
    text = emoji.demojize(text).replace(':', ' ')

    # WORDNINJA: Pecah hashtag
    hashtags = re.findall(r'#(\w+)', text)
    for ht in hashtags:
        split_ht = " ".join(wordninja.split(ht))
        text = text.replace(f'#{ht}', split_ht)

    # Hapus URL & Mention
    text = re.sub(r'http\S+|www\S+|@\w+', '', text)

    # NORMALISASI ALAY (Menggunakan Kamus dari Drive)
    words = text.split()
    text = " ".join([slang_dict.get(w, w) for w in words])

    # Bersihkan simbol sisa
    text = re.sub(r'[^a-z\s-]', ' ', text)

    # Stopword Removal (Menjaga Negasi)
    text = " ".join([w for w in text.split() if w not in final_stopwords])

    return text.strip()

#function cleaning Text

def clean_text_dummy(text):

    text = text.lower()

    # remove url
    text = re.sub(r'http\S+', '', text)

    # remove mention
    text = re.sub(r'@(\w+)', r'\1', text)

    # remove hashtag
    text = re.sub(r'#(\w+)', r'\1', text)

    # remove number
    text = re.sub(r'\d+', '', text)

    # remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))

    # remove extra whitespace
    text = text.strip()

    return text


normalisasi = { "yg": "yang", "dgn": "dengan", "dg": "dengan", "tdk": "tidak", "gk": "tidak"
, "ga": "tidak", "nggak": "tidak", "tak": "tidak", "bkn": "bukan", "krn": "karena"
, "dr": "dari", "dlm": "dalam", "pd": "pada", "utk": "untuk", "jd": "jadi", "jg": "juga"
, "sm": "sama", "sama2": "sama sama", "sy": "saya", "sya": "saya", "gw": "saya", "gue": "saya"
, "aku": "saya", "km": "kamu", "kmu": "kamu", "loe": "kamu", "lu": "kamu", "org": "orang"
, "byk": "banyak", "bnyk": "banyak", "sdh": "sudah", "udh": "sudah", "blm": "belum"
, "hrs": "harus", "hrus": "harus", "bs": "bisa", "bsa": "bisa", "aja": "saja", "doang": "saja"
, "tok": "saja", "nih": "ini", "ni": "ini", "ituu": "itu", "bgt": "banget", "bgtt": "banget"
, "amat": "sangat", "sangattt": "sangat", "tp": "tapi", "tpi": "tapi", "knp": "kenapa", "kpn": "kapan"
, "gmn": "bagaimana", "gmna": "bagaimana", "mn": "mana", "drmn": "darimana", "dimn": "dimana", "kmn": "kemana"
, "pgn": "ingin", "pngen": "ingin", "mau": "ingin", "trs": "terus", "trus": "terus", "udh": "sudah", "lg": "lagi"
, "lgi": "lagi", "skrg": "sekarang", "skrng": "sekarang", "dpt": "dapat", "dapet": "dapat", "ngasih": "memberi"
, "ngasi": "memberi", "ngambil": "mengambil", "ngaku": "mengaku", "ngomong": "berbicara", "ngeliat": "melihat"
, "ngerti": "mengerti", "pke": "pakai", "pkai": "pakai", "pakaii": "pakai", "krja": "kerja", "kerja2": "kerja kerja"
, "rkyat": "rakyat", "indo": "indonesia", "ind": "indonesia", "negri": "negeri"
, "pemrintah": "pemerintah", "presidenya": "presidennya", "pemimpin2": "pemimpin pemimpin"
}

def normalize_text(text):

    words = text.split()

    normalized = [normalisasi[word] if word in normalisasi else word for word in words]

    return " ".join(normalized)


# Function Menghilangkan Stopword
# =============================
# 1. Daftar kata negasi
# =============================

negasi = [
    "tidak","bukan","tak","kurang","tdk",
    "gak","ga","gk","nggak","ngga","enggak",
    "belum","jangan"
]


# =============================
# 2. Ambil stopword dari Sastrawi
# =============================

from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

factory = StopWordRemoverFactory()
stopwords = factory.get_stop_words()


# =============================
# 3. Pastikan negasi tidak ada di stopword
# =============================

stopwords = set(stopwords) - set(negasi)


# =============================
# 4. Function Menghilangkan Stopword
# =============================

def remove_stopwords(text):

    # menghindari error jika text kosong
    if not isinstance(text, str):
        return ""

    words = text.split()

    filtered = [word for word in words if word not in stopwords]

    return " ".join(filtered)

# Function Stemming
def stemming(text):

    return stemmer.stem(text)

#function Negasi Handling

def handle_negation(text):
    negasi = ["tidak","bukan","gak","ga","nggak","tak","kurang","tdk","enggak","gk","ngga","nda","ndak","jangan","belum"]

    words = text.split()
    result = []
    skip = False

    for i in range(len(words)):
        if skip:
            skip = False
            continue

        if words[i] in negasi and i+1 < len(words):
            result.append(words[i] + "_" + words[i+1])
            skip = True
        else:
            result.append(words[i])

    return " ".join(result)

# membuat preprocessing gabungan
def preprocess_text_gabungan(text):
    text = wordninja_processing(text)
    text = clean_text_dummy(text)
    text = normalize_text(text)
    text = remove_stopwords(text)
    text = stemming(text)
    text = handle_negation(text)
    return text