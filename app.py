"""
Disease Prediction Web App - Flask Backend
==========================================
Run: python app.py
Then open: http://localhost:5000
"""

from flask import Flask, request, jsonify, render_template
import joblib
import json
import numpy as np
import pandas as pd
import os

app = Flask(__name__)

# ─────────────────────────────────────────
# Load models & metadata
# ─────────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE, 'models')

print("Loading models...")
xgb_model = joblib.load(os.path.join(MODELS_DIR, 'xgboost_model.pkl'))
rf_model   = joblib.load(os.path.join(MODELS_DIR, 'random_forest_model.pkl'))
dt_model   = joblib.load(os.path.join(MODELS_DIR, 'decision_tree_model.pkl'))
knn_model  = joblib.load(os.path.join(MODELS_DIR, 'knn_model.pkl'))
le         = joblib.load(os.path.join(MODELS_DIR, 'label_encoder.pkl'))

with open(os.path.join(MODELS_DIR, 'symptom_list.json')) as f:
    SYMPTOM_LIST = json.load(f)

with open(os.path.join(MODELS_DIR, 'model_accuracies.json')) as f:
    MODEL_ACCURACIES = json.load(f)

MODEL_MAP = {
    'xgboost':       xgb_model,
    'random_forest': rf_model,
    'decision_tree': dt_model,
    'knn':           knn_model,
}

# Advice based on risk
ADVICE_MAP = {
    'HIGH':   ('🔴', '⚠️ Consult a doctor immediately'),
    'MEDIUM': ('🟡', '⚕️ Schedule a medical appointment soon'),
    'LOW':    ('🟢', '💊 Monitor symptoms and rest at home'),
}

def get_risk(confidence):
    if confidence >= 60:
        return 'HIGH'
    elif confidence >= 30:
        return 'MEDIUM'
    return 'LOW'


def predict(symptoms_input: list, model_name='xgboost', top_n=3):
    model = MODEL_MAP.get(model_name, xgb_model)

    # Build binary input vector
    vector = np.zeros(len(SYMPTOM_LIST))
    matched = []
    for s in symptoms_input:
        s = s.lower().strip()
        if s in SYMPTOM_LIST:
            vector[SYMPTOM_LIST.index(s)] = 1
            matched.append(s)

    if not matched:
        return {'error': 'No valid symptoms matched. Please check your input.'}

    input_df = pd.DataFrame([vector], columns=SYMPTOM_LIST)

    proba = model.predict_proba(input_df)[0]
    top_idx = proba.argsort()[-top_n:][::-1]

    predictions = []
    for idx in top_idx:
        disease = le.inverse_transform([idx])[0].title()
        confidence = round(float(proba[idx]) * 100, 1)
        predictions.append({'disease': disease, 'confidence': confidence})

    risk = get_risk(predictions[0]['confidence'])
    emoji, advice = ADVICE_MAP[risk]

    return {
        'predictions': predictions,
        'risk_level': risk,
        'risk_emoji': emoji,
        'advice': advice,
        'matched_symptoms': matched,
        'model_used': model_name,
    }


# ─────────────────────────────────────────
# Routes
# ─────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html',
                           symptoms=SYMPTOM_LIST,
                           accuracies=MODEL_ACCURACIES)


@app.route('/predict', methods=['POST'])
def predict_route():
    data = request.get_json()
    symptoms = data.get('symptoms', [])
    model_name = data.get('model', 'xgboost')

    if not symptoms:
        return jsonify({'error': 'Please select at least one symptom.'}), 400

    result = predict(symptoms, model_name=model_name, top_n=3)
    return jsonify(result)


@app.route('/symptoms')
def get_symptoms():
    return jsonify({'symptoms': SYMPTOM_LIST})


@app.route('/accuracies')
def get_accuracies():
    return jsonify(MODEL_ACCURACIES)


if __name__ == '__main__':
    print("✅ Server starting at http://localhost:5000")
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
