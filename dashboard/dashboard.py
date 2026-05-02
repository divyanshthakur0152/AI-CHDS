import cv2
import numpy as np
from collections import deque

def smooth_data(data, window=5):
    if len(data) < window:
        return data
    smoothed = []
    for i in range(len(data)):
        start = max(0, i - window)
        smoothed.append(int(sum(data[start:i+1]) / (i - start + 1)))
    return smoothed


def draw_graph(frame, score_history, status_history):
    h, w, _ = frame.shape
    graph_w = 380
    graph_h = 400

    graph = 255 * np.ones((graph_h, graph_w, 3), dtype=np.uint8)

    # ---------------- COLOR ZONES ----------------
    # Green zone (Normal)
    cv2.rectangle(graph, (40, 250), (340, 350), (200,255,200), -1)

    # Yellow zone (Suspicious)
    cv2.rectangle(graph, (40, 150), (340, 250), (200,255,255), -1)

    # Red zone (Cheating)
    cv2.rectangle(graph, (40, 50), (340, 150), (200,200,255), -1)

    # ---------------- AXES ----------------
    cv2.line(graph, (40, 350), (340, 350), (0,0,0), 2)
    cv2.line(graph, (40, 50), (40, 350), (0,0,0), 2)

    # ---------------- LABELS ----------------
    for i in range(0, 101, 20):
        y = 350 - int((i/100)*300)
        cv2.putText(graph, str(i), (5, y+5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,0,0), 1)

    cv2.putText(graph, "Score Trend", (100, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,0), 2)

    cv2.putText(graph, "Time →", (200, 380),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1)

    # ---------------- SMOOTH DATA ----------------
    smooth_scores = smooth_data(list(score_history))

    # ---------------- PLOT LINE ----------------
    if len(smooth_scores) > 1:
        for i in range(1, len(smooth_scores)):
            x1 = 40 + int((i-1)/100 * 300)
            y1 = 350 - int((smooth_scores[i-1]/100) * 300)

            x2 = 40 + int(i/100 * 300)
            y2 = 350 - int((smooth_scores[i]/100) * 300)

            cv2.line(graph, (x1,y1), (x2,y2), (255,0,0), 2)

            # 🔴 CHEATING SPIKE MARKER
            if status_history[i] == "Cheating":
                cv2.circle(graph, (x2, y2), 4, (0,0,255), -1)

    # ---------------- LEGEND ----------------
    cv2.putText(graph, "Green: Normal", (50, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,150,0), 1)

    cv2.putText(graph, "Yellow: Suspicious", (50, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,150,150), 1)

    cv2.putText(graph, "Red: Cheating", (50, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,0,150), 1)

    # ---------------- STATUS ----------------
    if len(status_history) > 0:
        cv2.putText(graph, f"Status: {status_history[-1]}",
                    (50, 370),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0,0,0), 2)

    # ---------------- RESIZE & MERGE ----------------
    graph = cv2.resize(graph, (graph_w, h))
    combined = np.hstack((frame, graph))

    return combined