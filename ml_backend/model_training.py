import os
import sys
import numpy as np
import librosa
import soundfile
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
from audio_features import extract_feature

# -----------------------------
# Map emotion codes
# -----------------------------
emotions_map = {
    '01': 'neutral',
    '02': 'calm',
    '03': 'happy',
    '04': 'sad',
    '05': 'angry',
    '06': 'fearful',
    '07': 'disgust',
    '08': 'surprised'
}

# -----------------------------
# Feature extraction
# -----------------------------
# Feature extraction moved to audio_features.extract_feature to avoid duplication

# -----------------------------
# Load dataset
# -----------------------------
BASE_DIR = os.path.dirname(__file__)
# Prefer the standard RAVDESS folder structure inside the repo
DATA_DIR = os.path.join(BASE_DIR, "ravdess_dataset", "audio_speech_actors_01-24")
# Fallback to direct ravdess_dataset if nested folder doesn't exist
if not os.path.isdir(DATA_DIR):
    DATA_DIR = os.path.join(BASE_DIR, "ravdess_dataset")

if not os.path.isdir(DATA_DIR):
    print(f"Dataset folder not found at: {DATA_DIR}")
    print("Please ensure the RAVDESS dataset is placed under 'ml_backend/ravdess_dataset/'.")
    sys.exit(1)

data, labels = [], []
total_wavs = 0
processed = 0
skipped = 0
for root, _, files in os.walk(DATA_DIR):
    wavs = [f for f in files if f.lower().endswith('.wav')]
    total_wavs += len(wavs)
    for file in wavs:
        parts = file.split("-")
        if len(parts) < 3:
            skipped += 1
            continue
        emotion_code = parts[2]
        emotion = emotions_map.get(emotion_code)
        if not emotion:
            skipped += 1
            continue
        feat = extract_feature(os.path.join(root, file))
        if feat is None:
            skipped += 1
            continue
        data.append(feat)
        labels.append(emotion)
        processed += 1
        if processed % 100 == 0:
            print(f"Processed {processed} files... (skipped {skipped})")

# Short dataset summary for transparency
print(f"Dataset summary: scanned={total_wavs}, processed={processed}, skipped={skipped}")

X = np.array(data)
y = np.array(labels)

if X.size == 0 or y.size == 0:
    print("No valid data extracted. Please check dataset path and file integrity.")
    sys.exit(1)

# -----------------------------
# Preprocessing
# -----------------------------
le = LabelEncoder()
y_enc = le.fit_transform(y)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_enc, test_size=0.2, random_state=42, stratify=y_enc
)

# Show per-class counts for transparency
train_counts = np.bincount(y_train, minlength=len(le.classes_))
test_counts = np.bincount(y_test, minlength=len(le.classes_))
print("Train class counts:", dict(zip(le.classes_, train_counts)))
print("Test class counts:", dict(zip(le.classes_, test_counts)))

# -----------------------------
# Train Random Forest model
# -----------------------------
model = RandomForestClassifier(n_estimators=500, random_state=42, n_jobs=-1, class_weight="balanced")
model.fit(X_train, y_train)

# -----------------------------
# Evaluate model
# -----------------------------
y_pred = model.predict(X_test)

acc = accuracy_score(y_test, y_pred)
print(f"🎯 Test Accuracy: {acc:.2f}\n")

print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=le.classes_))

# -----------------------------
# Save artifacts and optional prediction
# -----------------------------
def predict_emotion(file_path):
    feat = extract_feature(file_path).reshape(1, -1)
    feat_scaled = scaler.transform(feat)
    pred = model.predict(feat_scaled)
    return le.inverse_transform(pred)[0]

# Save model and preprocessors next to this script
out_dir = BASE_DIR
joblib.dump(model, os.path.join(out_dir, "emotion_model_rf.pkl"))
joblib.dump(scaler, os.path.join(out_dir, "scaler.pkl"))
joblib.dump(le, os.path.join(out_dir, "label_encoder.pkl"))
print(f"Saved model and preprocessors to: {out_dir}")

# Example prediction only if a valid file path is provided as an argument or exists locally
sample_path = None
if len(sys.argv) > 1:
    sample_path = sys.argv[1]
elif os.path.exists(os.path.join(BASE_DIR, "some_test_file.wav")):
    sample_path = os.path.join(BASE_DIR, "some_test_file.wav")

if sample_path and os.path.exists(sample_path):
    try:
        print("Predicted Emotion:", predict_emotion(sample_path))
    except Exception as e:
        print(f"Prediction failed for {sample_path}: {e}")