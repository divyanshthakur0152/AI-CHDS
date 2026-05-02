import cv2
import mediapipe as mp

# =========================
# INIT MEDIAPIPE
# =========================
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)


# =========================
# FUNCTION: PROCESS FRAME
# =========================
def process_frame(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    face_present = False
    looking_away = False

    if results.multi_face_landmarks:
        face_present = True

        for face_landmarks in results.multi_face_landmarks:
            nose = face_landmarks.landmark[1]

            # simple gaze logic
            if nose.x < 0.35 or nose.x > 0.65:
                looking_away = True

    return face_present, looking_away