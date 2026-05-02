import cv2
import mediapipe as mp

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True, max_num_faces=1)

prev_distance = 0
history = []

def get_mouth_status(frame):
    global prev_distance, history

    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = face_mesh.process(rgb)

    if not results.multi_face_landmarks:
        return "No Face"

    landmarks = results.multi_face_landmarks[0].landmark

    upper_lip = landmarks[13]
    lower_lip = landmarks[14]

    # pixel distance
    distance = abs(int(lower_lip.y * h) - int(upper_lip.y * h))

    # -------- NORMALIZATION FIX --------
    normalized = distance / h * 100

    # -------- LOGIC (YOUR ORIGINAL IDEA FIXED) --------

    if normalized > 2.5:   # FIXED threshold (was too high)
        status = "Talking"

    elif abs(distance - prev_distance) > 2:
        status = "Lip Movement"

    else:
        status = "Mouth Closed"

    prev_distance = distance

    # -------- SMOOTHING --------
    history.append(status)
    history = history[-5:]

    return max(set(history), key=history.count)