from flask import Flask, request, jsonify
import pickle

# =========================================================
# LOAD MODEL DAN VECTORIZER
# =========================================================
with open('model_classifier.pkl', 'rb') as f:
    model = pickle.load(f)

with open('tfidf_vectorizer.pkl', 'rb') as f:
    tfidf = pickle.load(f)

# =========================================================
# INISIALISASI FLASK APP
# =========================================================
app = Flask(__name__)

# =========================================================
# ENDPOINT: HOME
# =========================================================
@app.route('/', methods=['GET'])
def home():
    return jsonify({
        'message': 'API Klasifikasi Berita',
        'endpoints': {
            '/predict': 'POST - Prediksi kategori berita',
            '/predict_batch': 'POST - Prediksi multiple berita'
        }
    })

# =========================================================
# ENDPOINT: PREDIKSI SINGLE TEXT
# =========================================================
@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        
        if 'text' not in data:
            return jsonify({'error': 'Field "text" diperlukan'}), 400
        
        text = data['text']
        
        # Vectorize dan prediksi
        text_vec = tfidf.transform([text])
        prediction = model.predict(text_vec)[0]
        proba = model.predict_proba(text_vec)[0]
        
        # Mapping probabilitas ke kategori
        categories = model.classes_
        confidence = {cat: float(prob) for cat, prob in zip(categories, proba)}
        
        return jsonify({
            'text': text,
            'prediction': prediction,
            'confidence': confidence
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# =========================================================
# ENDPOINT: PREDIKSI BATCH (MULTIPLE TEXTS)
# =========================================================
@app.route('/predict_batch', methods=['POST'])
def predict_batch():
    try:
        data = request.get_json()
        
        if 'texts' not in data or not isinstance(data['texts'], list):
            return jsonify({'error': 'Field "texts" harus berupa array'}), 400
        
        texts = data['texts']
        
        # Vectorize dan prediksi
        texts_vec = tfidf.transform(texts)
        predictions = model.predict(texts_vec)
        probas = model.predict_proba(texts_vec)
        
        # Format hasil
        results = []
        categories = model.classes_
        
        for text, pred, proba in zip(texts, predictions, probas):
            confidence = {cat: float(prob) for cat, prob in zip(categories, proba)}
            results.append({
                'text': text,
                'prediction': pred,
                'confidence': confidence
            })
        
        return jsonify({'results': results})
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# =========================================================
# RUN APP
# =========================================================
if __name__ == '__main__':
    app.run(debug=True, host='127.0.0.1', port=5000)
