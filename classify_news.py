import re
import pandas as pd

INPUT="data/label_berita.csv"
OUTPUT="data/label_berita.csv"
KEYWORDS={
"Olahraga":["olahraga","sepak bola","liga","timnas","pssi","fifa","bola","badminton","tenis","basket","voli","atlet","formula 1","motogp","golf","tinju","piala","pertandingan","turnamen","juara","skor","klub","pelatih","pemain","stadion","marathon","atletik"],
"Politik":["politik","presiden","wapres","menteri","dpr","dprd","mpr","pilpres","pilkada","pemilu","capres","cawapres","partai","prabowo","jokowi","anies","ganjar","legislator","anggota dewan","gubernur","bupati","wali kota","kementerian","kabinet","pemerintah","pemerintahan","kpu","bawaslu","diplomat","negara","polri","kepolisian","polisi"],
"Ekonomi":["ekonomi","ppn","pajak","harga","rupiah","saham","bank","umkm","investasi","bisnis","dagang","perdagangan","inflasi","apbn","anggaran","tarif","bursa","pasar","modal","keuangan","bumn","impor","ekspor","migas","harga bbm","tiket","mrt","lrt","tol"],
"Kesehatan":["kesehatan","dokter","rumah sakit","pasien","sakit","penyakit","vaksin","bpjs","puskesmas","obat","virus","kanker","jantung","jiwa","gizi","kesehatan mental","covid","demam","ibu hamil","bayi"]}

def normalize(text): return " "+re.sub(r"[^a-z0-9]+"," ",str(text).lower())+" "
def classify(title,fallback):
    text=normalize(title); scores={}
    for category,keywords in KEYWORDS.items():
        scores[category]=sum(2 if len(keyword.strip())>12 else 1 for keyword in keywords if normalize(keyword).strip() in text)
    best_category=max(scores,key=scores.get); best_score=scores[best_category]; runner_up=sorted(scores.values(),reverse=True)[1]
    if best_score==0:
        if fallback in {"Olahraga","Politik","Ekonomi","Kesehatan"}: return fallback,"Fallback label awal TF-IDF",0.0
        return "Kesehatan","Fallback aman",0.0
    confidence=(best_score-runner_up)/max(best_score,1)
    return best_category,"Judul",round(min(1.0,confidence),4)

def main():
    df=pd.read_csv(INPUT)
    if "label_awal_tfidf" not in df.columns: df.rename(columns={"label_kategori":"label_awal_tfidf"},inplace=True)
    classified=df.apply(lambda row:classify(row["judul"],row["label_awal_tfidf"]),axis=1)
    df["label_kategori"]=classified.apply(lambda item:item[0]); df["metode_label"]=classified.apply(lambda item:item[1]); df["skor_label_judul"]=classified.apply(lambda item:item[2])
    df["status_label"]="Prediksi otomatis berdasarkan judul; perlu validasi terhadap isi berita"
    columns=["judul","tanggal","kategori","url","label_kategori","label_awal_tfidf","metode_label","skor_label_otomatis","skor_label_judul","status_label"]
    df=df[[column for column in columns if column in df.columns]]; df.to_csv(OUTPUT,index=False,encoding="utf-8-sig")
    print("Jumlah data:",len(df)); print(df["label_kategori"].value_counts().to_string())

if __name__=="__main__": main()
