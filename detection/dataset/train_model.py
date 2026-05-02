import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import joblib
import os

print("=== ML TRAINING STARTED ===")

# ---------------- FIXED DATA PATH ----------------
DATA_PATH = "detection/dataset/proctoring_dataset.csv"

# check file exists first (IMPORTANT FIX)
if not os.path.exists(DATA_PATH):
    print("❌ Dataset not found at:", DATA_PATH)
    print("👉 Fix: Run dataset_builder.py first OR check file location")
    exit()

# ---------------- LOAD DATA ----------------
df = pd.read_csv(DATA_PATH)
print("✅ Dataset loaded:", df.shape)

# ---------------- ENCODING ----------------
encoders = {}

for col in ["eye", "gaze", "head_pose", "mouth", "face"]:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

# label encoding
label_encoder = LabelEncoder()
df["label"] = label_encoder.fit_transform(df["label"])

# ---------------- FEATURES ----------------
X = df.drop("label", axis=1)
y = df["label"]

# ---------------- SPLIT ----------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------- MODEL ----------------
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# ---------------- ACCURACY ----------------
accuracy = model.score(X_test, y_test)
print("✅ Accuracy:", accuracy)

# ---------------- SAVE MODEL ----------------
joblib.dump(model, "proctor_model.pkl")
joblib.dump(encoders, "encoders.pkl")
joblib.dump(label_encoder, "label_encoder.pkl")

print("✅ MODEL TRAINED & SAVED SUCCESSFULLY")