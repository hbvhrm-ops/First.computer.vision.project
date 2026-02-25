"""
Hand-tracking Air Canvas using MediaPipe Tasks and OpenCV.
- Neon glow: strokes on a separate layer, Gaussian blurred, then merged.
- Red / Green / Blue buttons at top: touch with index tip to set color.
- Brush size: pinch (thumb–index) = thin, spread = thick.
- Fist = clear. Q = quit.
"""

import os
import sys
import urllib.request
import cv2
import numpy as np

# MediaPipe Tasks (works with 0.10.x)
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, HandLandmarkerResult
from mediapipe.tasks.python.vision.core import vision_task_running_mode
from mediapipe.tasks.python.vision.core import image as mp_image

# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------
INDEX_TIP = 8
INDEX_PIP = 6
THUMB_TIP = 4
MIDDLE_TIP = 12
MIDDLE_PIP = 10

GLOW_KERNEL = 25
GLOW_THICKNESS_MULT = 4
BRUSH_SIZE_MIN = 2
BRUSH_SIZE_MAX = 22

BUTTON_RADIUS = 35
BUTTON_Y = 55

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"


def get_model_path():
    """Return path to hand_landmarker.task, downloading if needed."""
    base = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(base, "hand_landmarker.task")
    if not os.path.isfile(path):
        print("Downloading hand_landmarker model...")
        try:
            urllib.request.urlretrieve(MODEL_URL, path)
            print("Downloaded.")
        except Exception as e:
            print(f"Download failed: {e}", file=sys.stderr)
            sys.exit(1)
    return path


def make_color_buttons(width):
    """Return list of (center_x, center_y, radius, BGR_color) in display (flipped) coords."""
    cx = width // 2
    step = width // 4
    return [
        (step, BUTTON_Y, BUTTON_RADIUS, (0, 0, 255)),   # Red
        (cx, BUTTON_Y, BUTTON_RADIUS, (0, 255, 0)),     # Green
        (width - step, BUTTON_Y, BUTTON_RADIUS, (255, 0, 0)),  # Blue
    ]


def index_touches_button(ix, iy, buttons):
    """Return (button_index, color) if index tip (ix, iy) touches a button, else (None, None)."""
    for i, (bx, by, r, color) in enumerate(buttons):
        if (ix - bx) ** 2 + (iy - by) ** 2 <= r ** 2:
            return i, color
    return None, None


def thumb_index_distance(landmarks, w, h):
    """Normalized 0–1 distance between thumb tip and index tip (in image space)."""
    t = landmarks[THUMB_TIP]
    i = landmarks[INDEX_TIP]
    dx = (t.x - i.x) * w
    dy = (t.y - i.y) * h
    dist_px = np.sqrt(dx * dx + dy * dy)
    dist_norm = np.clip((dist_px / 120.0), 0.0, 1.0)
    return dist_norm


def brush_size_from_pinch(dist_norm):
    """Map pinch distance (0–1) to brush size: pinch = thin, spread = thick."""
    t = np.clip(dist_norm, 0.0, 1.0)
    return int(BRUSH_SIZE_MIN + t * (BRUSH_SIZE_MAX - BRUSH_SIZE_MIN))


def draw_buttons(frame, buttons, current_color):
    """Draw circular buttons; highlight the one matching current_color."""
    for bx, by, r, color in buttons:
        if color == current_color:
            cv2.circle(frame, (bx, by), r + 3, (255, 255, 255), 2)
        cv2.circle(frame, (bx, by), r, color, -1)
        cv2.circle(frame, (bx, by), r, (255, 255, 255), 2)


def render_neon(canvas_display, glow_display, frame, white_3):
    """Merge glow (blurred) layer with sharp canvas, then overlay on frame where not white."""
    glow_32 = glow_display.astype(np.int32)
    canvas_32 = canvas_display.astype(np.int32)
    blended = np.clip(glow_32 + canvas_32, 0, 255).astype(np.uint8)
    return np.where(white_3, frame, blended)


def draw_hand_landmarks(frame, landmarks, connections):
    """Draw hand skeleton on frame (landmarks in pixel coords)."""
    for conn in connections:
        a, b = conn
        if a < len(landmarks) and b < len(landmarks):
            pt1 = (int(landmarks[a].x), int(landmarks[a].y))
            pt2 = (int(landmarks[b].x), int(landmarks[b].y))
            cv2.line(frame, pt1, pt2, (0, 255, 0), 1)
    for lm in landmarks:
        cv2.circle(frame, (int(lm.x), int(lm.y)), 3, (0, 255, 255), -1)


def main():
    try:
        model_path = get_model_path()
    except Exception as e:
        print(f"Model setup failed: {e}", file=sys.stderr)
        sys.exit(1)
    try:
        options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=vision_task_running_mode.VisionTaskRunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.7,
        min_tracking_confidence=0.5,
    )
        landmarker = HandLandmarker.create_from_options(options)
    except AttributeError as e:
        if "free" in str(e).lower() or "not found" in str(e).lower():
            print("MediaPipe native library could not be loaded on this system.")
            print("Try Python 3.10 or 3.11 with: pip install mediapipe==0.9.1.0", file=sys.stderr)
            sys.exit(1)
        raise
    except Exception as e:
        print(f"HandLandmarker init failed: {e}", file=sys.stderr)
        sys.exit(1)

    # Hand connections (same as MediaPipe hand landmark indices)
    HAND_CONNECTIONS = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (0, 9), (9, 10), (10, 11), (11, 12),
        (0, 13), (13, 14), (14, 15), (15, 16),
        (0, 17), (17, 18), (18, 19), (19, 20),
        (5, 9), (9, 13), (13, 17),
    ]

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open camera.")
        return

    canvas = None
    glow_layer = None
    prev_x, prev_y = None, None
    drawing = False
    brush_color = (0, 255, 0)
    frame_count = 0

    print("Controls:")
    print("  - Index up: draw (pinch = thin, spread = thick)")
    print("  - Touch Red/Green/Blue circles at top to change color")
    print("  - Fist: clear | Q: quit")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            h, w, _ = frame.shape
            if canvas is None:
                canvas = np.zeros((h, w, 3), dtype=np.uint8)
                canvas[:] = (255, 255, 255)
                glow_layer = np.zeros((h, w, 3), dtype=np.uint8)

            frame = cv2.flip(frame, 1)
            canvas_display = cv2.flip(canvas.copy(), 1)
            glow_display = cv2.flip(glow_layer.copy(), 1)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb_contiguous = np.ascontiguousarray(rgb)
            mp_img = mp_image.Image(image_format=mp_image.ImageFormat.SRGB, data=rgb_contiguous)
            timestamp_ms = frame_count
            frame_count += 1

            results = landmarker.detect_for_video(mp_img, timestamp_ms)

            buttons = make_color_buttons(w)
            current_x, current_y = None, None
            brush_size = 8

            if results.hand_landmarks:
                landmarks_norm = results.hand_landmarks[0]
                # Convert to pixel coords for display (frame is flipped, so same w,h)
                landmarks_px = [
                    type("LM", (), {"x": lm.x * w, "y": lm.y * h, "z": getattr(lm, "z", 0)})
                    for lm in landmarks_norm
                ]
                draw_hand_landmarks(frame, landmarks_px, HAND_CONNECTIONS)

                ix = int(landmarks_norm[INDEX_TIP].x * w)
                iy = int(landmarks_norm[INDEX_TIP].y * h)

                dist_norm = thumb_index_distance(landmarks_norm, w, h)
                brush_size = brush_size_from_pinch(dist_norm)

                hit_idx, hit_color = index_touches_button(ix, iy, buttons)
                if hit_idx is not None:
                    brush_color = hit_color
                    drawing = False
                    prev_x, prev_y = None, None
                else:
                    index_tip = landmarks_norm[INDEX_TIP]
                    index_pip = landmarks_norm[INDEX_PIP]
                    middle_tip = landmarks_norm[MIDDLE_TIP]
                    middle_pip = landmarks_norm[MIDDLE_PIP]
                    index_extended = index_tip.y < index_pip.y
                    index_folded = index_tip.y > index_pip.y
                    middle_folded = middle_tip.y > middle_pip.y
                    is_fist = index_folded and middle_folded

                    if is_fist:
                        canvas[:] = (255, 255, 255)
                        glow_layer[:] = 0
                        drawing = False
                        prev_x, prev_y = None, None
                    elif index_extended:
                        current_x, current_y = ix, iy
                        drawing = True
                    else:
                        drawing = False
                        prev_x, prev_y = None, None

            if drawing and current_x is not None:
                cx = w - 1 - current_x
                cy = current_y
                if prev_x is not None and prev_y is not None:
                    cv2.line(canvas, (prev_x, prev_y), (cx, cy), brush_color, brush_size, cv2.LINE_AA)
                    thick = max(2, min(brush_size * GLOW_THICKNESS_MULT, 80))
                    cv2.line(glow_layer, (prev_x, prev_y), (cx, cy), brush_color, thick, cv2.LINE_AA)
                prev_x, prev_y = cx, cy
            else:
                prev_x, prev_y = None, None

            k = GLOW_KERNEL if GLOW_KERNEL % 2 else GLOW_KERNEL + 1
            glow_display = cv2.GaussianBlur(glow_display, (k, k), 0)

            white = np.all(canvas_display == 255, axis=2)
            white_3 = np.stack([white, white, white], axis=2)
            combined = render_neon(canvas_display, glow_display, frame, white_3)

            draw_buttons(combined, buttons, brush_color)
            cv2.putText(
                combined,
                "Pinch=thin Spread=thick | Touch circles=color | Fist=clear | Q=quit",
                (10, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
            )
            cv2.imshow("Air Canvas", combined)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        landmarker.close()


if __name__ == "__main__":
    main()
