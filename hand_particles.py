"""
Hand-Tracking Particle System
------------------------------
Gestures:
  Open palm (spread fingers, hand relaxed) -> attracts particles toward palm
  Fist (all fingers curled)                -> strong repel / shockwave
  Point (only index finger up)             -> particles ORBIT your fingertip
  Peace sign (index + middle up)           -> VORTEX swirl, pulls in while spinning
  Pinch (thumb + index touching)           -> grab & drag a cluster of particles
  Two hands (any)                          -> energy bridge between palms

Controls:
  q - quit
  r - reset particles
  c - cycle color themes
"""

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np
import math
import random
import os
import urllib.request
import time

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
NUM_PARTICLES = 320
MAX_SPEED = 26
DAMPING = 0.965

ATTRACT_STRENGTH = 2600      # open palm pull
REPEL_STRENGTH = 9000        # fist push
REPEL_RADIUS = 320

ORBIT_RADIUS = 220           # point gesture capture range
ORBIT_PULL = 0.06            # how hard particles get pulled toward orbit ring
ORBIT_SPIN = 6.0             # tangential spin speed

VORTEX_RADIUS = 300          # peace sign capture range
VORTEX_PULL = 1400
VORTEX_SPIN = 5.0

PINCH_RADIUS = 170           # grab capture range (generous, was too tight before)
PINCH_DIST_THRESH = 45       # thumb/index tip distance to count as "pinched"
PINCH_LERP = 0.55            # how snappily grabbed particles follow the pinch point

CAM_WIDTH, CAM_HEIGHT = 1280, 720

COLOR_THEMES = [
    [(255, 80, 80), (80, 180, 255), (255, 220, 80)],
    [(0, 255, 180), (0, 120, 255), (180, 0, 255)],
    [(255, 255, 255), (180, 180, 180), (100, 100, 100)]
]

# ---------------------------------------------------------------------------
# MEDIAPIPE SETUP (Tasks API)
# ---------------------------------------------------------------------------
MODEL_PATH = "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)

if not os.path.exists(MODEL_PATH):
    print("Downloading hand landmark model (one-time, ~10MB)...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Done.")

base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
hand_options = mp_vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=mp_vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.6,
    min_tracking_confidence=0.6,
)
landmarker = mp_vision.HandLandmarker.create_from_options(hand_options)


# ---------------------------------------------------------------------------
# PARTICLE CLASS
# ---------------------------------------------------------------------------
class Particle:
    def __init__(self, w, h):
        self.x = random.uniform(0, w)
        self.y = random.uniform(0, h)
        self.vx = random.uniform(-1, 1)
        self.vy = random.uniform(-1, 1)
        self.base_radius = random.uniform(2, 4)
        self.color_idx = random.randint(0, 2)
        self.grabbed_by = None
        self.grab_offset = (0, 0)

    def apply_force(self, fx, fy):
        self.vx += fx
        self.vy += fy

    def update(self, w, h):
        speed = math.hypot(self.vx, self.vy)
        if speed > MAX_SPEED:
            scale = MAX_SPEED / speed
            self.vx *= scale
            self.vy *= scale

        self.vx *= DAMPING
        self.vy *= DAMPING

        self.x += self.vx
        self.y += self.vy

        if self.x < 0:
            self.x = w
        elif self.x > w:
            self.x = 0
        if self.y < 0:
            self.y = h
        elif self.y > h:
            self.y = 0

    def draw(self, frame, theme):
        color = theme[self.color_idx]
        cv2.circle(frame, (int(self.x), int(self.y)), int(self.base_radius), color, -1)


# ---------------------------------------------------------------------------
# HAND GEOMETRY / GESTURE HELPERS
# ---------------------------------------------------------------------------
def get_palm_center(landmarks, w, h):
    ids = [0, 5, 9, 13, 17]
    xs = [landmarks[i].x * w for i in ids]
    ys = [landmarks[i].y * h for i in ids]
    return sum(xs) / len(xs), sum(ys) / len(ys)


def finger_is_up(landmarks, tip_id, pip_id, wrist, w, h):
    """A finger counts as 'up' if its tip is farther from the wrist than
    its pip (middle) joint is. Works regardless of hand rotation better
    than a pure y-coordinate check."""
    tip = landmarks[tip_id]
    pip = landmarks[pip_id]
    tip_dist = math.hypot((tip.x - wrist.x) * w, (tip.y - wrist.y) * h)
    pip_dist = math.hypot((pip.x - wrist.x) * w, (pip.y - wrist.y) * h)
    return tip_dist > pip_dist * 1.15


def get_finger_states(landmarks, w, h):
    """Returns dict of which fingers are extended: thumb, index, middle, ring, pinky"""
    wrist = landmarks[0]
    return {
        "thumb": finger_is_up(landmarks, 4, 2, wrist, w, h),
        "index": finger_is_up(landmarks, 8, 6, wrist, w, h),
        "middle": finger_is_up(landmarks, 12, 10, wrist, w, h),
        "ring": finger_is_up(landmarks, 16, 14, wrist, w, h),
        "pinky": finger_is_up(landmarks, 20, 18, wrist, w, h),
    }


def get_pinch_info(landmarks, w, h):
    thumb = landmarks[4]
    index = landmarks[8]
    tx, ty = thumb.x * w, thumb.y * h
    ix, iy = index.x * w, index.y * h
    dist = math.hypot(tx - ix, ty - iy)
    midx, midy = (tx + ix) / 2, (ty + iy) / 2
    return dist, (midx, midy)


def classify_gesture(landmarks, w, h):
    """Decide gesture mode from finger states + pinch, in priority order."""
    pinch_dist, pinch_point = get_pinch_info(landmarks, w, h)
    fingers = get_finger_states(landmarks, w, h)
    fingertip = (landmarks[8].x * w, landmarks[8].y * h)

    up_count = sum(fingers.values())

    if pinch_dist < PINCH_DIST_THRESH:
        return "pinch", pinch_point, fingertip

    if fingers["index"] and fingers["middle"] and not fingers["ring"] and not fingers["pinky"]:
        return "peace", None, fingertip

    if fingers["index"] and not fingers["middle"] and not fingers["ring"] and not fingers["pinky"]:
        return "point", None, fingertip

    if up_count <= 1:
        return "fist", None, fingertip

    if up_count >= 4:
        return "open", None, fingertip

    return "neutral", None, fingertip


# ---------------------------------------------------------------------------
# MAIN LOOP
# ---------------------------------------------------------------------------
def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)

    ok, frame = cap.read()
    if not ok:
        print("Could not open webcam. Check your camera index/permissions.")
        return

    h, w = frame.shape[:2]
    particles = [Particle(w, h) for _ in range(NUM_PARTICLES)]
    theme_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = int(time.time() * 1000)
        results = landmarker.detect_for_video(mp_image, timestamp_ms)

        overlay = frame.copy()
        hand_data = []

        if results.hand_landmarks:
            for hidx, lm in enumerate(results.hand_landmarks):
                palm = get_palm_center(lm, w, h)
                mode, pinch_point, fingertip = classify_gesture(lm, w, h)

                hand_data.append({
                    "idx": hidx,
                    "palm": palm,
                    "mode": mode,
                    "pinch_point": pinch_point,
                    "fingertip": fingertip,
                })

                for point in lm:
                    px, py = int(point.x * w), int(point.y * h)
                    cv2.circle(overlay, (px, py), 3, (0, 255, 120), -1)

                label_pos = (int(palm[0]) - 30, int(palm[1]) - 30)
                cv2.putText(overlay, mode.upper(), label_pos,
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        # ---- apply forces ----
        for p in particles:
            grabbed_this_frame = False

            for hdata in hand_data:
                mode = hdata["mode"]
                hx, hy = hdata["palm"]

                if mode == "open":
                    dx, dy = hx - p.x, hy - p.y
                    dist = math.hypot(dx, dy) + 1e-6
                    force = min(ATTRACT_STRENGTH / (dist * dist) * 60, 2.2)
                    p.apply_force((dx / dist) * force, (dy / dist) * force)

                elif mode == "fist":
                    dx, dy = hx - p.x, hy - p.y
                    dist = math.hypot(dx, dy) + 1e-6
                    if dist < REPEL_RADIUS:
                        force = min(REPEL_STRENGTH / (dist * dist) * 60, 8.0)
                        p.apply_force(-(dx / dist) * force, -(dy / dist) * force)

                elif mode == "point":
                    fx, fy = hdata["fingertip"]
                    dx, dy = p.x - fx, p.y - fy
                    dist = math.hypot(dx, dy) + 1e-6
                    if dist < ORBIT_RADIUS:
                        # pull toward orbit ring + tangential spin = swirling orbit
                        radial_err = dist - (ORBIT_RADIUS * 0.45)
                        nx, ny = dx / dist, dy / dist
                        tx, ty = -ny, nx  # tangent direction
                        p.apply_force(-nx * radial_err * ORBIT_PULL,
                                      -ny * radial_err * ORBIT_PULL)
                        p.apply_force(tx * ORBIT_SPIN * 0.15, ty * ORBIT_SPIN * 0.15)

                elif mode == "peace":
                    fx, fy = hdata["fingertip"]
                    dx, dy = fx - p.x, fy - p.y
                    dist = math.hypot(dx, dy) + 1e-6
                    if dist < VORTEX_RADIUS:
                        nx, ny = dx / dist, dy / dist
                        tx, ty = -ny, nx
                        pull = min(VORTEX_PULL / (dist + 30) * 0.5, 3.0)
                        p.apply_force(nx * pull, ny * pull)
                        p.apply_force(tx * VORTEX_SPIN * 0.4, ty * VORTEX_SPIN * 0.4)

                elif mode == "pinch":
                    px, py = hdata["pinch_point"]
                    if p.grabbed_by == hdata["idx"]:
                        ox, oy = p.grab_offset
                        target_x = px + ox
                        target_y = py + oy
                        p.vx = (target_x - p.x) * PINCH_LERP
                        p.vy = (target_y - p.y) * PINCH_LERP
                        grabbed_this_frame = True
                    elif p.grabbed_by is None:
                        pdist = math.hypot(px - p.x, py - p.y)
                        if pdist < PINCH_RADIUS:
                            p.grabbed_by = hdata["idx"]
                            p.grab_offset = (p.x - px, p.y - py)
                            grabbed_this_frame = True

            if not grabbed_this_frame and p.grabbed_by is not None:
                still_pinching = any(
                    hd["idx"] == p.grabbed_by and hd["mode"] == "pinch"
                    for hd in hand_data
                )
                if not still_pinching:
                    p.grabbed_by = None

            p.update(w, h)

        # ---- energy bridge between two hands ----
        if len(hand_data) == 2:
            (x1, y1) = hand_data[0]["palm"]
            (x2, y2) = hand_data[1]["palm"]
            steps = 25
            for i in range(steps):
                t = i / steps
                bx = x1 + (x2 - x1) * t
                by = y1 + (y2 - y1) * t
                jitter = random.uniform(-6, 6)
                cv2.circle(overlay, (int(bx), int(by + jitter)), 2, (0, 255, 255), -1)

        theme = COLOR_THEMES[theme_idx]
        for p in particles:
            p.draw(overlay, theme)

        frame = cv2.addWeighted(overlay, 1.0, frame, 0.0, 0)

        cv2.putText(frame, "q:quit r:reset c:color | open=attract fist=repel point=orbit peace=vortex pinch=grab",
                    (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        cv2.imshow("Hand Particle System", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            particles = [Particle(w, h) for _ in range(NUM_PARTICLES)]
        elif key == ord('c'):
            theme_idx = (theme_idx + 1) % len(COLOR_THEMES)

    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()


if __name__ == "__main__":
    main()
