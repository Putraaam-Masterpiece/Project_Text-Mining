import html
import json
import os
import re
from collections import Counter
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

ROOT = os.path.dirname(__file__)
MODEL_PATH = os.path.join(ROOT, "model", "linear_svm_calibrated.joblib")
META_PATH = os.path.join(ROOT, "model", "vectorizer_metadata.json")
DATA_PATH = os.path.join(ROOT, "data", "label_berita.csv")
CONFUSION_PATH = os.path.join(ROOT, "confusion_matrix.png")

CATEGORY_CONFIG = {
    "Politik": {"color": "#7C3AED", "icon": "🏛️"},
    "Ekonomi": {"color": "#0EA5E9", "icon": "📈"},
    "Kesehatan": {"color": "#10B981", "icon": "🩺"},
    "Olahraga": {"color": "#F59E0B", "icon": "⚽"},
}

st.set_page_config(page_title="Smart News", page_icon="📰", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
[data-testid="stAppViewContainer"] { background: #f4f7fb; }
[data-testid="stHeader"] { background: rgba(244,247,251,.8); }
[data-testid="stSidebar"] { background: #111827; }
[data-testid="stSidebar"] * { color: #e5e7eb; }
[data-testid="stMetric"] { background: white; border: 1px solid #e5e7eb; border-radius: 14px; padding: 16px; }
.hero { background: linear-gradient(135deg,#172554 0%,#4338ca 58%,#7c3aed 100%); border-radius:22px; padding:34px 38px; color:white; margin-bottom:18px; }
.hero h1 { margin:0 0 8px 0; color:white; font-size:42px; }
.hero p { margin:0; color:#e0e7ff; font-size:17px; }
.prediction { background:white; border-radius:16px; border-left:6px solid var(--accent); padding:20px; }
.small-muted { color:#64748b; font-size:13px; }
.confidence-pill { display:inline-block; border-radius:999px; background:#eef2ff; color:#3730a3; padding:5px 10px; font-size:12px; font-weight:700; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    with open(META_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)
    return model, metadata

@st.cache_resource
def load_indonesian_preprocessor():
    return StemmerFactory().create_stemmer(), StopWordRemoverFactory().create_stop_word_remover()

@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_PATH)

model, metadata = load_model()
stemmer, stopword_remover = load_indonesian_preprocessor()
dataset = load_dataset()
features = metadata["features"]
idf = metadata["idf"]

NORMALIZATION_MAP = {"yg":"yang","tdk":"tidak","ga":"tidak","gak":"tidak","dgn":"dengan","pd":"pada","tgl":"tanggal","thn":"tahun","bln":"bulan"}

def cleaning(text):
    text = re.sub(r"https?://\S+", " ", str(text))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def case_folding(text): return text.lower()
def tokenize(text): return re.findall(r"[a-zA-Z0-9]+", text)
def normalize_tokens(tokens): return [NORMALIZATION_MAP.get(token, token) for token in tokens]
def remove_stopwords(tokens): return [token for token in tokens if stopword_remover.remove(token).strip() != ""]
def stem_tokens(tokens): return [stemmer.stem(token) for token in tokens]

def preprocess_text(text):
    raw = str(text).strip(); cleaned = cleaning(raw); folded = case_folding(cleaned)
    tokens = tokenize(folded); normalized = normalize_tokens(tokens)
    without_stopwords = remove_stopwords(normalized); stemmed = [stemmer.stem(token) for token in without_stopwords]
    stemmed = [token for token in stemmed if token]
    return {"raw":raw,"cleaning":cleaned,"case_folding":folded,"tokens":tokens,"normalized":normalized,"stopwords_removed":without_stopwords,"stemmed":stemmed}

def vectorize(text):
    counts = Counter(preprocess_text(text)["stemmed"])
    vector = np.zeros(len(features), dtype=float)
    for index, word in enumerate(features):
        frequency = counts.get(word, 0)
        if frequency: vector[index] = (1 + np.log(frequency)) * float(idf.get(word, 0))
    norm = np.linalg.norm(vector)
    if norm: vector /= norm
    return pd.DataFrame([vector], columns=features)

def predict_text(text):
    vector = vectorize(text)
    prediction = str(model.predict(vector)[0])
    probabilities = model.predict_proba(vector)[0] if hasattr(model, "predict_proba") else np.zeros(len(model.classes_))
    probability_frame = pd.DataFrame({"Kategori":model.classes_,"Probabilitas":probabilities}).sort_values("Probabilitas",ascending=False)
    return prediction, probability_frame

def confidence_label(probability):
    if probability >= 0.70: return "Tinggi"
    if probability >= 0.50: return "Sedang"
    return "Rendah"

if "history" not in st.session_state: st.session_state.history = []

with st.sidebar:
    st.markdown("## 📰 Smart News")
    st.caption("Text Classification Intelligence")
    page = st.radio("Navigasi", ["Beranda","Klasifikasi Tunggal","Klasifikasi Batch","Perbandingan Berita","Analitik Model","Eksplorasi Dataset"], label_visibility="collapsed")

if page == "Beranda":
    st.markdown('<div class="hero"><h1>Smart News</h1><p>Platform cerdas untuk mengklasifikasikan berita ke dalam kategori Olahraga, Politik, Ekonomi, dan Kesehatan.</p></div>', unsafe_allow_html=True)
    col1,col2,col3,col4 = st.columns(4)
    col1.metric("Jumlah Berita",f"{len(dataset):,}"); col2.metric("Kategori",dataset["label_kategori"].nunique()); col3.metric("Fitur TF-IDF",len(features)); col4.metric("Mode Analisis","Real-time")
    st.subheader("Ringkasan Dataset")
    distribution = dataset["label_kategori"].value_counts().rename_axis("Kategori").reset_index(name="Jumlah")
    st.bar_chart(distribution.set_index("Kategori"))
    st.caption("Distribusi merupakan weak label otomatis, bukan ground truth manual.")

elif page == "Klasifikasi Tunggal":
    st.markdown("## Klasifikasi Berita Tunggal")
    text = st.text_area("Teks berita", height=220, placeholder="Contoh: Presiden dan DPR membahas rancangan kebijakan nasional...")
    if st.button("Analisis Sekarang", type="primary"):
        if not text.strip(): st.warning("Masukkan teks berita terlebih dahulu.")
        else:
            prediction, probabilities = predict_text(text); confidence=float(probabilities.iloc[0]["Probabilitas"]); category=CATEGORY_CONFIG[prediction]
            st.markdown(f'<div class="prediction" style="--accent:{category["color"]}"><h1>{category["icon"]} {prediction}</h1><span class="confidence-pill">{confidence:.1%} · Confidence {confidence_label(confidence)}</span></div>',unsafe_allow_html=True)
            st.bar_chart(probabilities.set_index("Kategori")); st.dataframe(probabilities,hide_index=True)
            with st.expander("Lihat teks yang diproses"):
                pipeline=preprocess_text(text)
                rows=[("Teks awal",pipeline["raw"]),("Cleaning",pipeline["cleaning"]),("Case folding",pipeline["case_folding"]),("Tokenization"," | ".join(pipeline["tokens"])),("Normalization"," | ".join(pipeline["normalized"])),("Stopword removal"," | ".join(pipeline["stopwords_removed"])),("Stemming"," | ".join(pipeline["stemmed"]))]
                st.dataframe(pd.DataFrame(rows,columns=["Tahapan","Hasil aktual"]),hide_index=True)

elif page == "Klasifikasi Batch":
    st.markdown("## Klasifikasi Banyak Berita")
    tab1,tab2=st.tabs(["Tempel Teks","Unggah CSV"]); batch_texts=[]
    with tab1:
        batch_input=st.text_area("Satu judul atau teks berita per baris",height=220)
        if batch_input.strip(): batch_texts=[line.strip() for line in batch_input.splitlines() if line.strip()]
    with tab2:
        uploaded=st.file_uploader("Pilih file CSV",type=["csv"])
        if uploaded:
            upload_frame=pd.read_csv(uploaded); column=st.selectbox("Kolom teks",upload_frame.columns); batch_texts=upload_frame[column].dropna().astype(str).tolist()
    if batch_texts and st.button("Klasifikasikan Seluruh Berita",type="primary"):
        rows=[]
        for index,text in enumerate(batch_texts):
            prediction,probabilities=predict_text(text); confidence=float(probabilities.iloc[0]["Probabilitas"])
            rows.append({"No":index+1,"Teks Berita":text,"Prediksi":prediction,"Confidence":confidence,"Level":confidence_label(confidence)})
        result=pd.DataFrame(rows); st.dataframe(result.style.format({"Confidence":"{:.1%}"}),hide_index=True)
        st.download_button("Unduh Semua Hasil",result.to_csv(index=False).encode("utf-8"),file_name="hasil_batch_smart_news.csv",mime="text/csv")

elif page == "Perbandingan Berita":
    st.markdown("## Perbandingan Berita")
    count=st.slider("Jumlah berita",2,4,2); texts=[]
    columns=st.columns(count)
    for index,column in enumerate(columns):
        with column: texts.append(st.text_area(f"Berita {index+1}",height=150,key=f"compare_{index}"))
    if st.button("Bandingkan",type="primary"):
        valid=[text.strip() for text in texts if text.strip()] 
        if len(valid)<2: st.warning("Isi minimal dua berita untuk membandingkan.")
        else:
            rows=[]
            for index,text in enumerate(valid,1):
                prediction,probabilities=predict_text(text); rows.append({"Berita":f"Berita {index}","Teks":text,"Prediksi":prediction,"Confidence":float(probabilities.iloc[0]["Probabilitas"])})
            comparison=pd.DataFrame(rows); st.dataframe(comparison.style.format({"Confidence":"{:.1%}"}),hide_index=True)

elif page == "Analitik Model":
    st.markdown("## Analitik Model")
    result_file=os.path.join(ROOT,"hasil_evaluasi_klasifikasi_judul.txt")
    evaluation_text=open(result_file,"r",encoding="utf-8").read() if os.path.exists(result_file) else ""
    accuracy_match=re.search(r"Accuracy:\s*([0-9.]+)",evaluation_text); accuracy=float(accuracy_match.group(1)) if accuracy_match else 0.6667
    col1,col2,col3,col4=st.columns(4); col1.metric("Akurasi",f"{accuracy:.2%}"); col2.metric("Dokumen Latih","480"); col3.metric("Dokumen Uji","120"); col4.metric("Fitur","1.000")
    left,right=st.columns([1,1])
    with left:
        st.subheader("Confusion Matrix")
        if os.path.exists(CONFUSION_PATH): st.image(CONFUSION_PATH,use_container_width=True)
        else: st.warning("Berkas confusion matrix belum tersedia.")
    with right:
        st.subheader("Metode Training")
        st.markdown("- Algoritma: **LinearSVC**\n- Kalibrasi: **CalibratedClassifierCV**\n- Cross-validation: **3-fold**\n- Pembobotan kelas: **Balanced**")
        st.warning("Skor mengukur kesesuaian terhadap label otomatis, bukan ground truth manual.")
    with st.expander("Lihat hasil evaluasi lengkap"): st.code(evaluation_text,language="text")

else:
    st.markdown("## Eksplorasi Dataset")
    category_filter=st.multiselect("Filter kategori",sorted(dataset["label_kategori"].dropna().unique()),default=[]); keyword=st.text_input("Cari judul atau URL")
    filtered=dataset.copy()
    if category_filter: filtered=filtered[filtered["label_kategori"].isin(category_filter)]
    if keyword:
        mask=filtered.astype(str).apply(lambda column:column.str.contains(keyword,case=False,na=False)).any(axis=1); filtered=filtered[mask]
    st.dataframe(filtered,hide_index=True); st.download_button("Unduh Dataset Terfilter",filtered.to_csv(index=False).encode("utf-8"),file_name="dataset_smart_news_filtered.csv",mime="text/csv")

st.divider(); st.caption("Smart News • Linear SVM + TF-IDF • Prediksi hanya untuk demonstrasi; label otomatis memerlukan validasi manusia.")
