import requests
import json

# =========================================================
# KONFIGURASI
# =========================================================
BASE_URL = "http://localhost:5000"

# =========================================================
# TEST 1: HOME ENDPOINT
# =========================================================
print("=== TEST 1: HOME ENDPOINT ===")
response = requests.get(f"{BASE_URL}/")
print(json.dumps(response.json(), indent=2, ensure_ascii=False))

# =========================================================
# TEST 2: PREDIKSI SINGLE TEXT
# =========================================================
print("\n=== TEST 2: PREDIKSI SINGLE TEXT ===")
data = {
    "text": "Menteri keuangan mengumumkan kebijakan pajak baru untuk UMKM"
}
response = requests.post(f"{BASE_URL}/predict", json=data)
print(json.dumps(response.json(), indent=2, ensure_ascii=False))

# =========================================================
# TEST 3: PREDIKSI BATCH
# =========================================================
print("\n=== TEST 3: PREDIKSI BATCH ===")
data = {
    "texts": [
        "Pemerintah sedang merancang aturan baru untuk pemilu tahun depan.",
        "Tim basket nasional berhasil memperoleh medali emas.",
        "Perusahaan rintisan menciptakan teknologi AI terbaru."
    ]
}
response = requests.post(f"{BASE_URL}/predict_batch", json=data)
print(json.dumps(response.json(), indent=2, ensure_ascii=False))
