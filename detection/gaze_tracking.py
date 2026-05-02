import cv2
import mediapipe as mp

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=False)

history = []

def get_gaze_status(frame):
    global history

    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    result = face_mesh.process(rgb)

    if not result.multi_face_landmarks:
        return "No Face"

    lm = result.multi_face_landmarks[0].landmark

    nose = lm[1]
    left = lm[33]
    right = lm[263]

    eye_center = (left.x + right.x) * w / 2
    nose_x = nose.x * w

    if nose_x < eye_center - 20:
        direction = "Left"
    elif nose_x > eye_center + 20:
        direction = "Right"
    else:
        direction = "Center"

    history.append(direction)
    history = history[-5:]
