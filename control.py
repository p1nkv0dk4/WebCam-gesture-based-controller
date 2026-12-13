# Webcam gesture controller. See README.md for setup and usage.
import math
import subprocess
import time
from collections import deque, Counter

import cv2
import mediapipe as mp
import pyautogui

pyautogui.PAUSE = 0
screen_w, screen_h = pyautogui.size()

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

PINCH_THRESHOLD = 0.25
HISTORY_SIZE = 7
MARGIN = 0.2
CURSOR_SMOOTHING = 0.3
COOLDOWN = 0.6


def dist(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def fingers_extended(points):
    wrist = points[0]
    fingers = {"index": (8, 6), "middle": (12, 10),
               "ring": (16, 14), "pinky": (20, 18)}
    return {name: dist(points[tip], wrist) > dist(points[pip], wrist)
            for name, (tip, pip) in fingers.items()}


def classify(points):
    hand_size = dist(points[0], points[9])
    pinch_ratio = dist(points[4], points[8]) / hand_size

    if pinch_ratio < PINCH_THRESHOLD:
        return "PINCH", pinch_ratio

    f = fingers_extended(points)
    if all(f.values()):
        return "OPEN PALM", pinch_ratio
    if f["index"] and f["middle"] and not f["ring"] and not f["pinky"]:
        return "PEACE", pinch_ratio
    if f["index"] and not f["middle"] and not f["ring"] and not f["pinky"]:
        return "POINTING", pinch_ratio
    return "UNKNOWN", pinch_ratio


def map_to_screen(x_norm, y_norm):
    x = (x_norm - MARGIN) / (1 - 2 * MARGIN)
    y = (y_norm - MARGIN) / (1 - 2 * MARGIN)
    x = min(max(x, 0), 1)
    y = min(max(y, 0), 1)
    sx = 5 + x * (screen_w - 10)
    sy = 5 + y * (screen_h - 10)
    return sx, sy


options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.7,
    min_tracking_confidence=0.7,
)

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)

prev_time = 0
fps = 0
history = deque(maxlen=HISTORY_SIZE)

control_on = False
prev_stable = "NONE"
last_action_time = 0
cursor_x, cursor_y = pyautogui.position()

with HandLandmarker.create_from_options(options) as landmarker:
    while True:
        success, frame = cap.read()
        if not success:
            print("Could not read from webcam")
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect_for_video(mp_image, int(time.time() * 1000))

        raw_gesture = "NONE"
        pinch_ratio = 0.0
        points = None
        conf = 0.0

        if result.hand_landmarks:
            hand = result.hand_landmarks[0]
            conf = result.handedness[0][0].score
            points = [(int(lm.x * w), int(lm.y * h)) for lm in hand]

            for a, b in HAND_CONNECTIONS:
                cv2.line(frame, points[a], points[b], (0, 255, 0), 2)
            for p in points:
                cv2.circle(frame, p, 5, (0, 0, 255), -1)

            raw_gesture, pinch_ratio = classify(points)

        history.append(raw_gesture)
        stable = Counter(history).most_common(1)[0][0]

        # ---------- CONTROL ----------
        now = time.time()
        if control_on and points is not None:
            if stable == "POINTING":
                tx, ty = map_to_screen(hand[8].x, hand[8].y)
                cursor_x += (tx - cursor_x) * CURSOR_SMOOTHING
                cursor_y += (ty - cursor_y) * CURSOR_SMOOTHING
                pyautogui.moveTo(cursor_x, cursor_y)

            if stable != prev_stable and now - last_action_time > COOLDOWN:
                if stable == "PINCH":
                    pyautogui.click()
                    last_action_time = now
                elif stable == "PEACE":
                    subprocess.run(["playerctl", "play-pause"])
                    last_action_time = now
        prev_stable = stable

        # ---------- DISPLAY ----------
        if prev_time:
            instant = 1 / (now - prev_time)
            fps = instant if fps == 0 else 0.9 * fps + 0.1 * instant
        prev_time = now

        # Dark semi-transparent HUD panel
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 125), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.55, frame, 0.45, 0)

        # Control zone (area of the camera view that maps to the screen)
        cv2.rectangle(frame, (int(MARGIN * w), int(MARGIN * h)),
                      (int((1 - MARGIN) * w), int((1 - MARGIN) * h)),
                      (255, 255, 255), 1)

        cv2.putText(frame, f"Gesture: {stable}", (10, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        cv2.putText(frame, f"Confidence: {conf * 100:.0f}%   FPS: {int(fps)}",
                    (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        status = "CONTROL: ON" if control_on else "CONTROL: OFF (press c)"
        color = (0, 255, 0) if control_on else (0, 165, 255)
        cv2.putText(frame, status, (10, 105),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        cv2.imshow("Gesture Controller", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("c"):
            control_on = not control_on

cap.release()
cv2.destroyAllWindows()
