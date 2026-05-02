import cv2
import csv
import os
from datetime import datetime

from detection.eye_tracking import get_eye_status
from detection.gaze_tracking import get_gaze_status
from detection.mouth_detection import get_mouth_status
from detection.face_detection import get_face_status

# ---------------- PATH FIX ----------------
DATA_PATH = "detection/dataset/proctoring_dataset.csv"

os.makedirs("detection/dataset", exist_ok=True)

# create file with header if not exists
if not os.path.exists(DATA_PATH):
    with open(DATA_PATH, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "eye", "gaze", "head_pose",
            "mouth", "face", "label"
        ])

cap = cv2.VideoCapture(0)

print("Press keys:")
print("N = Normal | S = Suspicious | C = Cheating | Q = Quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    # ---------------- DETECTIONS ----------------
    eye = get_eye_status(frame)
    gaze = get_gaze_status(frame)
    mouth = get_mouth_status(frame)
    face = get_face_status(frame)

    cv2.putText(frame, "N/S/C to label data", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)

    cv2.imshow("Dataset Builder", frame)

    key = cv2.waitKey(1) & 0xFF

    label = None

    if key == ord('n'):
        label = "Normal"
    elif key == ord('s'):
        label = "Suspicious"
    elif key == ord('c'):
        label = "Cheating"
    elif key == ord('q'):
        break

    if label:
        with open(DATA_PATH, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                eye,
                gaze,
                "Unknown",   # head pose placeholder (for now)
                mouth,
                face,
                label
            ])

        print("Saved:", label)

cap.release()
cv2.destroyAllWindows()

print("Dataset saved at:", DATA_PATH)