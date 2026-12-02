# 🖱️ AI Virtual Mouse

Control a cursor with your hand using only a webcam. Move, click, double-click, right-click and change slides with gestures.

### 👉 [Try the live web demo](https://khuhroyasin.github.io/ai-virtual-mouse/)

<!-- Drag a screenshot or a short demo video here while editing this file -->

## Two versions

| Version | What it does |
|---|---|
| **Web demo** (`index.html`) | Runs in the browser. A browser cannot move your real mouse, so it controls a virtual cursor on a demo page. |
| **Desktop version** (`ai_virtual_mouse_v2.py`) | Python + OpenCV + MediaPipe + PyAutoGUI. Controls your real mouse and keyboard. |

## Gestures

| Gesture | Action |
|---|---|
| ☝️ Only index finger up | Move cursor |
| ✌️ Index + middle up and touching | Left click (twice quickly = double click) |
| 🤏 Thumb + index pinch | Right click |
| 🖐️ Open palm, thumb near index base / away | Next / previous slide |
| Fist or any other pose | Rest |

## How it works

MediaPipe Hand Landmarker finds 21 points on the hand. Finger states and distances (measured relative to hand size, so they work at any distance from the camera) decide the gesture. Cursor movement is smoothed and mapped from an active box in the camera frame to the whole screen. The cursor holds still while fingers close in for a click, so clicks land where you aimed.

## Run the desktop version

```bash
pip install mediapipe==0.10.14 "numpy<2" opencv-python==4.10.0.84 pyautogui
python ai_virtual_mouse_v2.py
```

Emergency stop: move your real mouse to the top-left corner of the screen.

## Tech stack

Python, OpenCV, MediaPipe, PyAutoGUI · JavaScript, HTML Canvas

## Author

**Muhammad Yaseen Ali** · [@khuhroyasin](https://github.com/khuhroyasin)
