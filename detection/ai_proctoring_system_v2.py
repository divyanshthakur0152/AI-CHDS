import cv2
import numpy as np
from datetime import datetime
from collections import deque
import matplotlib.pyplot as plt
import os

from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors

from detection.eye_tracking import get_eye_status
from detection.gaze_tracking import get_gaze_status
from detection.mouth_detection import get_mouth_status
from detection.face_detection import get_face_status
from detection.object_detection import detect_objects
from detection.head_pose import get_head_pose

from detection.dataset.ml_detector import predict_cheating
from dashboard.dashboard import draw_graph

print("=== AI PROCTORING SYSTEM STARTED ===")

try:
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not cap.isOpened():
        print("❌ Camera failed")
        input("Press Enter to exit...")
        exit()

    print("✅ Camera opened")

    cv2.namedWindow("AI PROCTORING SYSTEM", cv2.WINDOW_NORMAL)

    # ---------------- VARIABLES ----------------
    score = 100
    status = "Normal"
    logs = []

    frame_count = 0

    score_history = deque(maxlen=100)
    status_history = deque(maxlen=100)

    # ---------------- ALERT ----------------
    def show_alert_screen():
        alert = np.zeros((600, 1000, 3), dtype=np.uint8)
        alert[:] = (0, 0, 255)

        cv2.putText(alert, "CHEATING DETECTED", (150, 250),
                    cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 4)

        cv2.putText(alert, "EXAM TERMINATED", (180, 350),
                    cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 4)

        cv2.imshow("AI PROCTORING SYSTEM", alert)
        cv2.waitKey(3000)

    # ---------------- REPORT ----------------
    def generate_report(score_history, status_history, logs, final_score, final_status):

        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

        report_file = f"AI_Report_{timestamp}.pdf"
        graph_file = f"score_graph_{timestamp}.png"

        plt.figure()
        plt.plot(score_history, label="Score")

        behavior_map = {"Normal": 0, "Suspicious": 1, "Cheating": 2}
        plt.plot([behavior_map.get(s, 0) for s in status_history], label="Behavior")

        plt.legend()
        plt.title("AI Proctoring Analysis")
        plt.savefig(graph_file)
        plt.close()

        doc = SimpleDocTemplate(report_file)
        styles = getSampleStyleSheet()

        content = []

        content.append(Paragraph("<b>AI PROCTORING REPORT</b>", styles["Title"]))
        content.append(Spacer(1, 20))

        summary = [
            ["Parameter", "Value"],
            ["Score", str(final_score)],
            ["Status", final_status],
            ["Time", timestamp]
        ]

        table = Table(summary)
        table.setStyle(TableStyle([
            ("GRID", (0, 0), (-1, -1), 1, colors.black),
            ("BACKGROUND", (0, 0), (-1, 0), colors.grey),
        ]))

        content.append(table)
        content.append(Spacer(1, 20))

        content.append(Image(graph_file, width=400, height=200))
        content.append(Spacer(1, 20))

        log_data = [["Time", "Event"]]
        for log in logs:
            parts = log.split(" - ")
            if len(parts) == 2:
                log_data.append(parts)

        log_table = Table(log_data)
        log_table.setStyle(TableStyle([
            ("GRID", (0, 0), (-1, -1), 1, colors.black),
            ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
        ]))

        content.append(log_table)
        doc.build(content)

        if os.path.exists(graph_file):
            os.remove(graph_file)

        print(f"✅ Report saved: {report_file}")

    # ---------------- MAIN LOOP ----------------
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        frame = cv2.resize(frame, (640, 480))

        frame_count += 1

        # ---------------- DETECTIONS ----------------
        eye = get_eye_status(frame)
        gaze = get_gaze_status(frame)
        mouth = get_mouth_status(frame)
        face = get_face_status(frame)
        head_pose = get_head_pose(frame)

        objects = []
        if frame_count % 10 == 0:
            objects, _ = detect_objects(frame)

        # ---------------- FEATURE ENGINEERING (FIXED + WEIGHTED) ----------------
        eye_val = 2 if eye in ["Left", "Right"] else 0
        gaze_val = 3 if gaze in ["Left", "Right", "Up"] else 0
        mouth_val = 1 if mouth in ["Talking", "Lip Movement"] else 0
        face_val = 4 if face in ["No Face", "Multiple Faces"] else 0

        head_pose_val = 0
        if head_pose == "Left":
            head_pose_val = 2
        elif head_pose == "Right":
            head_pose_val = 2
        elif head_pose == "Down":
            head_pose_val = 3
        elif head_pose == "Up":
            head_pose_val = 1

        features = [
            eye_val,
            gaze_val,
            mouth_val,
            face_val,
            head_pose_val
        ]

        # ---------------- ML PREDICTION ----------------
        prob = predict_cheating(features)

        print("PROB:", prob)  # DEBUG

        # ---------------- SCORE ----------------
        score = max(0, min(100, 100 - prob))

        # ---------------- STATUS ENGINE (FIXED DYNAMIC) ----------------
        if prob >= 60:
            status = "Cheating"
        elif prob >= 30:
            status = "Suspicious"
        else:
            status = "Normal"

        # ---------------- LOGS ----------------
        logs.append(f"{datetime.now().strftime('%H:%M:%S')} - {status}")
        logs = logs[-10:]

        score_history.append(score)
        status_history.append(status)

        # ---------------- ALERT ----------------
        if score < 33:
            show_alert_screen()
            generate_report(list(score_history), list(status_history), logs, score, status)
            break

        # ---------------- UI ----------------
        cv2.putText(frame, f"Score: {score}", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

        cv2.putText(frame, f"Status: {status}", (20, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        combined = draw_graph(frame, score_history, status_history)

        cv2.imshow("AI PROCTORING SYSTEM", combined)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    print("🛑 Program Ended")

except Exception as e:
    print("❌ ERROR:", e)