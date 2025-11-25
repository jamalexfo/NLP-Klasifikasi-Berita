# API Klasifikasi Berita

API untuk mengklasifikasikan berita ke dalam kategori: Politik, Olahraga, dan Teknologi.

## Instalasi

```bash
pip install -r requirements.txt
```

## Cara Menggunakan

### 1. Training Model

Jalankan script untuk melatih model dan menyimpannya:

```bash
python train_model.py
```

File yang dihasilkan:
- `model_classifier.pkl` - Model Naive Bayes
- `tfidf_vectorizer.pkl` - TF-IDF Vectorizer

### 2. Menjalankan API

```bash
python api.py
```

API akan berjalan di `http://localhost:5000`

### 3. Testing API

Di terminal baru, jalankan:

```bash
python test_api.py
```

## Endpoints

### GET /
Informasi tentang API

### POST /predict
Prediksi single text

**Request:**
```json
{
  "text": "Pemerintah mengumumkan kebijakan baru"
}
```

**Response:**
```json
{
  "text": "Pemerintah mengumumkan kebijakan baru",
  "prediction": "politik",
  "confidence": {
    "politik": 0.85,
    "olahraga": 0.10,
    "teknologi": 0.05
  }
}
```

### POST /predict_batch
Prediksi multiple texts

**Request:**
```json
{
  "texts": [
    "Tim nasional menang 3-1",
    "Smartphone baru diluncurkan"
  ]
}
```

**Response:**
```json
{
  "results": [
    {
      "text": "Tim nasional menang 3-1",
      "prediction": "olahraga",
      "confidence": {...}
    },
    {
      "text": "Smartphone baru diluncurkan",
      "prediction": "teknologi",
      "confidence": {...}
    }
  ]
}
```

## Testing dengan cURL

```bash
# Single prediction
curl -X POST http://localhost:5000/predict -H "Content-Type: application/json" -d "{\"text\":\"Presiden menghadiri pertemuan internasional\"}"

# Batch prediction
curl -X POST http://localhost:5000/predict_batch -H "Content-Type: application/json" -d "{\"texts\":[\"Tim basket menang\",\"Aplikasi AI baru\"]}"
```
