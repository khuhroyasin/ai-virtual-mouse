"""
AI Virtual Mouse v2 (MediaPipe + OpenCV + PyAutoGUI)

Install: pip install mediapipe==0.10.14 "numpy<2" opencv-python==4.10.0.84 pyautogui

Gestures (hand upright, palm facing the camera):
  Only INDEX finger up                   -> MOVE the cursor
  Thumb + index pinch (in MOVE pose)     -> RIGHT click
  INDEX + MIDDLE up, tips touching       -> LEFT click  (do it twice quickly = double click)
  Fist / any other pose                  -> REST (nothing happens, safe to lower your hand)
  SLIDES (open palm, all 4 fingers up), using thumb tip <-> index base distance:
      thumb comes close to index base    -> NEXT slide     (right arrow)
      thumb moves away from index base   -> PREVIOUS slide (left arrow)
      (return the thumb to the middle position between two slide changes)

Keys (click on the camera window first): p = pause/resume, q = quit
EMERGENCY STOP: push your real mouse into the TOP-LEFT corner of the screen.
"""
import time
import cv2
import numpy as np
import pyautogui
import mediapipe as mp

# ---------------- settings (tune these) ----------------
CAM_W, CAM_H = 640, 480
FRAME_R = 110             # margin (px) of the active box inside the camera frame
SMOOTH = 5                # higher = smoother cursor but slower response
LEFT_THRESH = 0.30        # index-middle tip distance / hand size  -> left click
RIGHT_THRESH = 0.28       # thumb-index tip distance / hand size   -> right click
FREEZE_THRESH = 0.45      # below this the cursor holds still (so pinching doesn't shift it)
SLIDE_NEAR = 0.30         # thumb tip <-> index base / hand size: below this = NEXT slide
SLIDE_FAR = 0.70          # above this = PREVIOUS slide
SLIDE_COOLDOWN = 0.7      # minimum seconds between two slide changes
SLIDE_NEEDS_OPEN_PALM = True   # True: slide gesture works only with an open palm (no accidental
                               # slide changes while moving the cursor). False: works in any pose.
# --------------------------------------------------------

pyautogui.FAILSAFE = False   # we do our own emergency-stop check (top-left corner)
pyautogui.PAUSE = 0          # default is 0.1 s per call, which makes the cursor laggy

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

TIPS = [8, 12, 16, 20]   # index, middle, ring, pinky tips
PIPS = [6, 10, 14, 18]


def fingers_up(lm):
    """[index, middle, ring, pinky] -> True if finger is raised."""
    return [lm[t].y < lm[p].y for t, p in zip(TIPS, PIPS)]


def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
    screen_w, screen_h = pyautogui.size()

    hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1,
                           min_detection_confidence=0.75,
                           min_tracking_confidence=0.75)

    prev = None                  # smoothed cursor position
    left_latched = False         # True while a left click gesture is being held
    right_latched = False
    paused = False
    slide_armed = False          # thumb must pass through the middle zone before a slide change
    last_slide = 0.0
    slide_msg, slide_msg_t = "", 0.0
    p_time = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        # emergency stop: real mouse in the top-left corner
        mx, my = pyautogui.position()
        if mx <= 0 and my <= 0:
            print("Emergency stop (mouse in top-left corner).")
            break

        res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        cv2.rectangle(frame, (FRAME_R, FRAME_R), (w - FRAME_R, h - FRAME_R), (255, 0, 255), 2)

        mode = "PAUSED" if paused else "NO HAND"
        info = ""
        now = time.time()

        if res.multi_hand_landmarks:
            hand = res.multi_hand_landmarks[0]
            lm = hand.landmark
            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

            if not paused:
                pt = lambda i: np.array([lm[i].x * w, lm[i].y * h])
                up = fingers_up(lm)
                size = max(1.0, float(np.linalg.norm(pt(0) - pt(9))))   # wrist -> middle knuckle
                r_im = float(np.linalg.norm(pt(8) - pt(12))) / size     # index-middle gap
                r_ti = float(np.linalg.norm(pt(4) - pt(8))) / size      # thumb-index gap
                r_tb = float(np.linalg.norm(pt(4) - pt(5))) / size      # thumb tip - index base
                info = f"idx-mid {r_im:.2f} | thumb-idx {r_ti:.2f} | thumb-base {r_tb:.2f}"

                # ---------- SLIDES: thumb tip <-> index base distance ----------
                slide_active = all(up) or not SLIDE_NEEDS_OPEN_PALM
                if slide_active:
                    if SLIDE_NEAR <= r_tb <= SLIDE_FAR:
                        slide_armed = True            # neutral zone: ready for the next change
                    elif slide_armed and now - last_slide > SLIDE_COOLDOWN:
                        if r_tb < SLIDE_NEAR:
                            pyautogui.press("right")
                            slide_msg = "NEXT SLIDE >>"
                        else:
                            pyautogui.press("left")
                            slide_msg = "<< PREVIOUS SLIDE"
                        slide_msg_t = now
                        last_slide = now
                        slide_armed = False
                else:
                    slide_armed = False

                if up == [True, False, False, False]:
                    # ---------- MOVE (+ right click by pinching) ----------
                    left_latched = False
                    mode = "MOVE"
                    if r_ti < RIGHT_THRESH:
                        mode = "RIGHT CLICK"
                        if not right_latched:
                            pyautogui.rightClick()
                            right_latched = True
                    else:
                        if r_ti > RIGHT_THRESH * 1.3:
                            right_latched = False
                        if r_ti > FREEZE_THRESH:
                            tip = pt(8)
                            tx = np.interp(tip[0], (FRAME_R, w - FRAME_R), (0, screen_w))
                            ty = np.interp(tip[1], (FRAME_R, h - FRAME_R), (0, screen_h))
                            target = np.array([np.clip(tx, 3, screen_w - 4),
                                               np.clip(ty, 3, screen_h - 4)])
                            if prev is None:
                                prev = np.array(pyautogui.position(), dtype=float)
                            prev = prev + (target - prev) / SMOOTH
                            pyautogui.moveTo(prev[0], prev[1])
                        else:
                            mode = "HOLD"   # fingers closing in: keep cursor still

                elif up == [True, True, False, False]:
                    # ---------- LEFT click: index + middle touching ----------
                    right_latched = False
                    prev = None
                    if r_im < LEFT_THRESH:
                        mode = "LEFT CLICK"
                        if not left_latched:
                            pyautogui.click()
                            left_latched = True
                    else:
                        mode = "READY"
                        if r_im > LEFT_THRESH * 1.3:
                            left_latched = False

                else:
                    mode = "SLIDE CONTROL" if all(up) and slide_active else "REST"
                    prev = None
                    left_latched = right_latched = False
        else:
            prev = None
            left_latched = right_latched = False
            slide_armed = False

        fps = 1.0 / max(1e-6, now - p_time)
        p_time = now
        cv2.putText(frame, f"Mode: {mode}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(frame, f"FPS {fps:.0f}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        if now - slide_msg_t < 0.8:
            cv2.putText(frame, slide_msg, (w // 2 - 130, h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 255), 3)
        if info:
            cv2.putText(frame, info, (10, h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        cv2.putText(frame, "p=pause  q=quit", (10, h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
        cv2.imshow("AI Virtual Mouse", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("p"):
            paused = not paused
            prev = None

    cap.release()
    cv2.destroyAllWindows()
    hands.close()


if __name__ == "__main__":
    main()
