from ultralytics import YOLO
from datetime import datetime
import cv2

# ---------------- LOAD MODEL ----------------
model = YOLO("yolov8n.pt")

# Only cheating-related objects
CHEATING_OBJECTS = ["cell phone", "book", "laptop"]

# To avoid duplicate spam logs
last_detected = {}

# ---------------- FUNCTION ----------------
def detect_objects(frame):
    global last_detected

    detected_objects = []
    detected_logs = []

    # Run YOLO (optimized size)
    results = model(frame, imgsz=320, conf=0.5, verbose=False)

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            label = model.names[cls]

            if label in CHEATING_OBJECTS:
                detected_objects.append(label)

                # Time
                current_time = datetime.now().strftime("%H:%M:%S")

                # Avoid duplicate logs within 3 seconds
                if label not in last_detected or \
                   (datetime.now() - last_detected[label]).seconds > 3:

                    detected_logs.append(f"{label} at {current_time}")
                    last_detected[label] = datetime.now()

                # Draw bounding box
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                color = (0, 0, 255)

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    return detected_objects, detected_logs