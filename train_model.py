# =========================================================
# 1. DATASET BERITA MINI
# =========================================================
texts = [
    # Politik
    "Pemerintah mengumumkan kebijakan baru mengenai anggaran nasional untuk tahun depan.",
    "Partai oposisi mengkritik kebijakan ekonomi yang dinilai merugikan masyarakat.",
    "Presiden menghadiri pertemuan internasional untuk membahas kerja sama antar negara.",
    # Olahraga
    "Tim nasional berhasil memenangkan pertandingan dengan skor 3-1 dan lolos ke final.",
    "Pemain bintang itu mengalami cedera saat latihan dan harus absen selama dua minggu.",
    "Klub sepak bola terkenal tersebut sedang mencari pelatih baru untuk musim depan.",
    # Teknologi
    "Perusahaan teknologi meluncurkan smartphone terbaru dengan fitur kamera canggih.",
    "Startup baru ini mengembangkan aplikasi kecerdasan buatan untuk kesehatan.",
    "Para ilmuwan berhasil menciptakan chip komputer yang lebih cepat dan efisien."
]

labels = [
    "politik", "politik", "politik",
    "olahraga", "olahraga", "olahraga",
    "teknologi", "teknologi", "teknologi"
]

# =========================================================
# 1.1 DUPLIKASI DATASET (SUPAYA ADA POLA)
# =========================================================
texts = texts * 5
labels = labels * 5

# =========================================================
# 2. IMPORT LIBRARIES
# =========================================================
import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.naive_bayes import MultinomialNB

# =========================================================
# 3. SPLIT DATA (TRAIN & TEST)
# =========================================================
X_train, X_test, y_train, y_test = train_test_split(
    texts, labels, test_size=0.33, random_state=42, stratify=labels
)

# =========================================================
# 4. TF-IDF VECTORISER
# =========================================================
tfidf = TfidfVectorizer()
X_train_vec = tfidf.fit_transform(X_train)
X_test_vec = tfidf.transform(X_test)

# ----------------------
# 4.1 Ubah Sparse Matrix ke DataFrame
# ----------------------
df_vectors = pd.DataFrame(
    X_train_vec.toarray(),
    columns=tfidf.get_feature_names_out()
)

# ----------------------
# 4.2 Tampilkan 10 baris pertama
# ----------------------
print(df_vectors.head(10))

# =========================================================
# 5. TRAINING MODEL
# =========================================================
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# =========================================================
# 6. EVALUASI
# =========================================================
y_pred = model.predict(X_test_vec)
print("Akurasi:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# =========================================================
# 7. PREDIKSI TEKS BARU
# =========================================================
contoh_baru = [
    "Pemerintah sedang merancang aturan baru untuk pemilu tahun depan.",
    "Tim basket nasional berhasil memperoleh medali emas.",
    "Perusahaan rintisan menciptakan teknologi AI terbaru."
]

contoh_vec = tfidf.transform(contoh_baru)
hasil_prediksi = model.predict(contoh_vec)

print("\n=== PREDIKSI TEKS BARU ===")
for teks, pred in zip(contoh_baru, hasil_prediksi):
    print(f"\nTeks: {teks}")
    print(f"Prediksi: {pred}")

# =========================================================
# 8. SIMPAN MODEL DAN VECTORIZER DENGAN PICKLE
# =========================================================
with open('model_classifier.pkl', 'wb') as f:
    pickle.dump(model, f)

with open('tfidf_vectorizer.pkl', 'wb') as f:
    pickle.dump(tfidf, f)

print("\n=== MODEL BERHASIL DISIMPAN ===")
print("- model_classifier.pkl")
print("- tfidf_vectorizer.pkl")
