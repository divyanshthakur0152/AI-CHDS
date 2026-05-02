import os
import joblib
import numpy as np
import pandas as pd

print("=== ML DETECTOR STARTED ===")

# ---------------- PATH FIX ----------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODEL_PATH = os.path.join(BASE_DIR, "proctor_model.pkl")

# ---------------- LOAD MODEL ----------------
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"❌ Model not found at: {MODEL_PATH}")

model = joblib.load(MODEL_PATH)
print("✅ Model loaded successfully")

# ---------------- FEATURE NAMES (MUST MATCH TRAINING) ----------------
FEATURE_NAMES = ["eye", "gaze", "mouth", "face", "objects"]


# ---------------- PREDICTION FUNCTION ----------------
def predict_cheating(features):
    """
    features must be list of 5 values:
    [eye, gaze, mouth, face, objects]
    """

    try:
        # Convert to DataFrame (FIX for sklearn warning)
        df = pd.DataFrame([features], columns=FEATURE_NAMES)

        # Predict probability
        prob = model.predict_proba(df)[0][1]

        return int(prob * 100)

    except Exception as e:
        print("❌ Prediction error:", e)
        return 0