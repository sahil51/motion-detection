"""
Simple Motion Detection App
============================
Uses OpenCV background subtraction to detect motion from a webcam feed.

Controls:
  q / ESC  - Quit
  s        - Save a snapshot of the current frame
  r        - Reset the background model

Requirements:
  pip install opencv-python numpy
"""

import cv2
import numpy as np
import datetime
import os
import sys
import argparse

# ── Colours ──────────────────────────────────────────────────────────────────
GREEN  = (0, 255, 0)
RED    = (0, 0, 255)
WHITE  = (255, 255, 255)
BLACK  = (0, 0, 0)
CYAN   = (255, 255, 0)
YELLOW = (0, 255, 255)


def parse_args():
    parser = argparse.ArgumentParser(description="Advanced Motion & Human Detection App")
    parser.add_argument(
        "--source", type=int, default=0,
        help="Camera device index (default: 0)",
    )
    parser.add_argument(
        "--min-area", type=int, default=3000,
        help="Minimum contour area to count as motion (default: 3000)",
    )
    parser.add_argument(
        "--person-mode", action="store_true", default=True,
        help="Enable HOG Person Detection (default: True)",
    )
    parser.add_argument(
        "--snapshot-dir", type=str, default="snapshots",
        help="Directory to save snapshots (default: ./snapshots)",
    )
    parser.add_argument(
        "--no-display", action="store_true",
        help="Run without GUI window (headless mode)",
    )
    return parser.parse_args()


def create_overlay(frame, motion_detected, person_count, contour_count, fps):
    """Draw an informational overlay on the frame."""
    h, w = frame.shape[:2]

    # ── Top status bar ───────────────────────────────────────────────────
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 50), BLACK, -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    # Status text
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cv2.putText(frame, now, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1)
    cv2.putText(
        frame, f"FPS: {fps:.0f}", (w - 120, 35),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1,
    )

    # ── Identifiers ──────────────────────────────────────────────────────
    status_parts = []
    colour = GREEN
    
    if person_count > 0:
        status_parts.append(f"HUMAN DETECTED: {person_count}")
        colour = RED
    elif motion_detected:
        status_parts.append(f"MOTION: {contour_count} regions")
        colour = YELLOW
    else:
        status_parts.append("SECURE / NO MOVEMENT")

    label = " | ".join(status_parts)

    # Pulsing border if something detected
    if motion_detected or person_count > 0:
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), colour, 3)

    # Bottom status bar
    overlay2 = frame.copy()
    cv2.rectangle(overlay2, (0, h - 40), (w, h), BLACK, -1)
    cv2.addWeighted(overlay2, 0.6, frame, 0.4, 0, frame)

    cv2.putText(
        frame, label, (10, h - 12),
        cv2.FONT_HERSHEY_SIMPLEX, 0.65, colour, 2,
    )

    # Keyboard shortcuts hint
    cv2.putText(
        frame, "[Q]uit  [S]napshot  [R]eset", (w - 300, h - 12),
        cv2.FONT_HERSHEY_SIMPLEX, 0.45, CYAN, 1,
    )


def save_snapshot(frame, snapshot_dir):
    """Save the current frame as a timestamped PNG."""
    os.makedirs(snapshot_dir, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(snapshot_dir, f"snapshot_{ts}.png")
    cv2.imwrite(path, frame)
    print(f"[INFO] Snapshot saved → {path}")


def main():
    args = parse_args()

    # ── Open camera ──────────────────────────────────────────────────────
    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera {args.source}")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    # ── Initialize Detectors ─────────────────────────────────────────────
    # Human detector (HOG)
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    # Background subtractor
    bg_subtractor = cv2.createBackgroundSubtractorMOG2(
        history=500, varThreshold=32, detectShadows=True
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    print(f"[INFO] Camera {args.source} opened successfully")
    print(f"[INFO] Person Detection: {'ENABLED' if args.person_mode else 'DISABLED'}")
    print("[INFO] Controls: 'q'=Quit, 's'=Snapshot, 'r'=Reset BG\n")

    prev_time = cv2.getTickCount()
    fps = 0.0
    
    # Motion persistence variables
    motion_persistence_count = 0
    MOTION_TIMEOUT = 15  # frames to keep 'motion' tag after it stops

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                continue

            clean_frame = frame.copy()

            # ── FPS calculation ──────────────────────────────────────────
            curr_time = cv2.getTickCount()
            time_diff = (curr_time - prev_time) / cv2.getTickFrequency()
            if time_diff > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / time_diff)
            prev_time = curr_time

            # ── 1. Person Detection (HOG) ────────────────────────────────
            person_boxes = []
            if args.person_mode:
                # Resize for faster processing
                small_frame = cv2.resize(frame, (0, 0), fx=0.8, fy=0.8)
                boxes, weights = hog.detectMultiScale(
                    small_frame, winStride=(8, 8), padding=(8, 8), scale=1.05
                )
                
                # Scale boxes back
                for (x, y, w, h) in boxes:
                    rx, ry, rw, rh = int(x / 0.8), int(y / 0.8), int(w / 0.8), int(h / 0.8)
                    person_boxes.append((rx, ry, rw, rh))
                    cv2.rectangle(frame, (rx, ry), (rx + rw, ry + rh), RED, 2)
                    cv2.putText(frame, "HUMAN", (rx, ry - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, RED, 2)

            # ── 2. Motion Detection Pipeline ─────────────────────────────
            blurred = cv2.GaussianBlur(frame, (21, 21), 0)
            fg_mask = bg_subtractor.apply(blurred)
            _, fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
            fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel, iterations=2)
            fg_mask = cv2.dilate(fg_mask, kernel, iterations=3)

            contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            motion_count = 0
            for contour in contours:
                area = cv2.contourArea(contour)
                if area < args.min_area:
                    continue
                motion_count += 1
                x, y, w, h = cv2.boundingRect(contour)
                cv2.rectangle(frame, (x, y), (x + w, y + h), YELLOW, 1)

            # ── 3. Logic: Continuous Movement Tracking ───────────────────
            if motion_count > 0 or len(person_boxes) > 0:
                motion_persistence_count = MOTION_TIMEOUT
                detected = True
            else:
                if motion_persistence_count > 0:
                    motion_persistence_count -= 1
                    detected = True
                else:
                    detected = False

            # ── Overlay & Display ────────────────────────────────────────
            create_overlay(frame, detected, len(person_boxes), motion_count, fps)

            if not args.no_display:
                cv2.imshow("Advanced Motion & Human Detector", frame)

            # ── Key handling ─────────────────────────────────────────────
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("s"):
                save_snapshot(clean_frame, args.snapshot_dir)
            elif key == ord("r"):
                bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=32, detectShadows=True)
                print("[INFO] Background model reset")

    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("[INFO] Cleanup complete")


if __name__ == "__main__":
    main()
