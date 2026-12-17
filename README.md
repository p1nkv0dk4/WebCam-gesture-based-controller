# Webcam Gesture-Based Controller

Control your computer with hand gestures using only a laptop webcam.
Built with Python, OpenCV and Google MediaPipe (Hand Landmarker, Tasks API).

## Gestures

| Gesture | Action |
|---|---|
| Pointing (index finger) | Move the mouse cursor |
| Pinch (thumb + index) | Click |
| Peace sign | Play / pause media |
| Open palm | Rest pose (no action) |

Press `c` in the video window to toggle control ON/OFF (starts OFF).
Press `q` to quit.

## How it works

1. OpenCV captures webcam frames.
2. MediaPipe Hand Landmarker returns 21 hand landmarks per frame.
3. Gestures are classified with geometric rules:
   - Pinch: thumb-tip to index-tip distance divided by hand size.
   - Finger extended: fingertip is farther from the wrist than its middle joint.
4. A majority vote over the last 7 frames removes flicker.
5. Cursor position is smoothed with a moving average, and actions fire only when the gesture changes (with a cooldown).

## Setup (Ubuntu / Debian)

```bash
sudo apt install python3-venv python3-tk python3-dev playerctl v4l-utils
python3 -m venv gesture-env
source gesture-env/bin/activate
pip install -r requirements.txt

# Download the MediaPipe model
wget -O hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
```

### Requirements and notes

- **X11 session required.** `pyautogui` does not work on Wayland. Choose "Ubuntu on Xorg" at the login screen.
- **Smooth 30 FPS:** some webcams lower their frame rate automatically. If FPS is low, run:
  ```bash
  v4l2-ctl -d /dev/video0 --set-ctrl=exposure_dynamic_framerate=0
  ```
- Good lighting improves tracking.
- Emergency stop: move the mouse into a screen corner (pyautogui failsafe).

## Run

```bash
python control.py
```

## Tech

Python, OpenCV, MediaPipe 1.3.0 (Tasks API), pyautogui, playerctl

## Demo Video Link

https://drive.google.com/drive/folders/1b-2zm-VQHpRN8mUiS-pwtUAP7Khds5UA?usp=sharing
