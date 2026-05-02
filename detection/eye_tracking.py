import cv2
import numpy as np
import mediapipe as mp
from collections import deque
import math

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    refine_landmarks=True,
    max_num_faces=1
)

# ---------------- HISTORY (stability) ----------------
eye_direction_history = deque(maxlen=7)
blink_history = deque(maxlen=10)

# ---------------- EAR FUNCTION ----------------
def eye_aspect_ratio(eye_points):
    # vertical distances
    A = np.linalg.norm(np.array(eye_points[1]) - np.array(eye_points[5]))
    B = np.linalg.norm(np.array(eye_points[2]) - np.array(eye_points[4]))

    # horizontal distance
    C = np.linalg.norm(np.array(eye_points[0]) - np.array(eye_points[3]))

    ear = (A + B) / (2.0 * C + 1e-6)
    return ear

# ---------------- MAIN FUNCTION ----------------
def get_eye_status(frame):
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    if not results.multi_face_landmarks:
        return "No Face"

    landmarks = results.multi_face_landmarks[0].landmark

    # ---------------- KEY POINTS ----------------
    left_eye_idx = [33, 160, 158, 133, 153, 144]
    right_eye_idx = [362, 385, 387, 263, 373, 380]

    left_eye = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in left_eye_idx]
    right_eye = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in right_eye_idx]

    # ---------------- EAR (BLINK DETECTION) ----------------
    left_ear = eye_aspect_ratio(left_eye)
    right_ear = eye_aspect_ratio(right_eye)
    avg_ear = (left_ear + right_ear) / 2.0

    # Blink threshold
    if avg_ear < 0.20:
        blink_history.append("Blink")
    else:
        blink_history.append("Open")

    blink_status = "Blinking" if blink_history.count("Blink") > 2 else "Open"

    # ---------------- GAZE DIRECTION (IMPROVED) ----------------
    left_corner = landmarks[33]
    right_corner = landmarks[263]
    nose = landmarks[1]

    left_x = int(left_corner.x * w)
    right_x = int(right_corner.x * w)
    nose_x = int(nose.x * w)

    center_eye = (left_x + right_x) // 2

    if nose_x < center_eye - 15:
        direction = "Left"
    elif nose_x > center_eye + 15:
        direction = "Right"
    else:
        direction = "Center"

    # ---------------- STABILITY FILTER ----------------
    eye_direction_history.append(direction)

    final_direction = max(set(eye_direction_history),
                          key=eye_direction_history.count)

    # ---------------- FINAL COMBINATION ----------------
    if blink_status == "Blinking":
        return "Blink"

    return final_direction