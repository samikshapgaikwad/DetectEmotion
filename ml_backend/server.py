import os
import tempfile
from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import joblib
from audio_features import extract_feature

# Paths
BASE_DIR = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE_DIR, "emotion_model_rf.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "scaler.pkl")
ENCODER_PATH = os.path.join(BASE_DIR, "label_encoder.pkl")

# Load artifacts
model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
label_encoder = joblib.load(ENCODER_PATH)

app = Flask(__name__)
CORS(app)



@app.get("/health")
def health():
    return jsonify({"status": "ok"})


@app.post("/predict")
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file part"}), 400
    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No selected file"}), 400

    # Save to a temporary file to leverage existing extraction logic
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(file.read())
        tmp_path = tmp.name
    try:
        feat = extract_feature(tmp_path)
    finally:
        try:
            os.remove(tmp_path)
        except Exception:
            pass

    if feat is None:
        return jsonify({"error": "Could not extract features from audio"}), 400

    feat_scaled = scaler.transform(feat.reshape(1, -1))
    pred_idx = model.predict(feat_scaled)[0]
    emotion = label_encoder.inverse_transform([pred_idx])[0]
    return jsonify({"emotion": emotion})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
