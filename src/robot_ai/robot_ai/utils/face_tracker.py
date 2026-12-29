"""Face tracker for Skye: ESP32 MJPEG stream in, face position out.

Standalone test (no ROS, no arm movement, just prints):
    python3 face_tracker.py              # finds the camera itself
    python3 face_tracker.py 192.168.137.23
    python3 face_tracker.py --show       # also opens a window
    python3 -m robot_ai.utils.face_tracker --recognize
    python3 -m robot_ai.utils.face_tracker 127.0.0.1 --show

Later, in ROS, the loop body becomes: read latest frame, detect,
publish the offset / nudge the arm through the action queue.
"""

import os
import sys
import time
from pathlib import Path

try:
    from robot_ai.utils.camera import open_camera
except ImportError:
    from camera import open_camera

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
import cv2
import numpy as np

# --- settings you may need to flip once, on the real arm ---
# If Skye turns away from your face instead of towards it, flip a sign.
BASE_SIGN = 1        # base servo direction vs face left/right
WRIST_SIGN = 1       # wrist servo direction vs face up/down
DEADBAND = 0.08      # ignore offsets smaller than this (fraction of frame)
MAX_STEP_DEG = 3.0   # biggest nudge per update, degrees
SMOOTHING = 0.5      # 0 = raw position, 1 = never moves; 0.5 is a start


class FaceTracker:
    """YuNet face detection + position maths. No arm movement here."""

    def __init__(self, model_dir=None):
        # Find the YuNet model: given folder, env var, models/ next to
        # this file, or models/ in/above the folder you ran it from.
        here = Path(__file__).parent
        candidates = [Path(model_dir)] if model_dir else []
        if os.environ.get("SKYE_MODEL_DIR"):
            candidates.append(Path(os.environ["SKYE_MODEL_DIR"]))
        candidates += [here / "models", Path.cwd() / "models",
                       Path.cwd().parent / "models"]
        model_file = None
        for folder in candidates:
            if (folder / "face_detection_yunet_2023mar.onnx").exists():
                model_file = folder / "face_detection_yunet_2023mar.onnx"
                break
        if model_file is None:
            looked = "\n  ".join(str(c) for c in candidates)
            raise SystemExit(
                "YuNet model not found. Looked in:\n  " + looked +
                "\nCopy your models folder (with "
                "face_detection_yunet_2023mar.onnx) next to "
                "face_tracker.py, or set SKYE_MODEL_DIR to its folder.")
        self.detector = cv2.FaceDetectorYN.create(
            str(model_file), "", (320, 320), score_threshold=0.7,
        )
        self._smooth_center = None

    def track(self, frame):
        """One BGR frame -> tracked face dict, or None if no face.

        Same shape as recamera.py's tracked_objects entries, plus the
        offsets the arm needs: offset_x/y in -1..1 (0 = dead center),
        and suggested servo nudges in degrees, deadband applied.
        """
        height, width = frame.shape[:2]
        self.detector.setInputSize((width, height))
        _, faces = self.detector.detect(frame)
        if faces is None or len(faces) == 0:
            self._smooth_center = None
            return None

        # Biggest face wins - that is the person Skye is talking to.
        face = max(np.asarray(faces, dtype=np.float32),
                   key=lambda f: f[2] * f[3])
        x, y, w, h = (float(face[0]), float(face[1]),
                      float(face[2]), float(face[3]))
        center = (x + w / 2, y + h / 2)

        # Smooth the center so the arm does not jitter on noisy boxes.
        if self._smooth_center is None:
            self._smooth_center = center
        else:
            a = SMOOTHING
            self._smooth_center = (
                a * self._smooth_center[0] + (1 - a) * center[0],
                a * self._smooth_center[1] + (1 - a) * center[1],
            )
        cx, cy = self._smooth_center

        offset_x = (cx - width / 2) / (width / 2)    # -1 left, +1 right
        offset_y = (cy - height / 2) / (height / 2)  # -1 up, +1 down
        return {
            "center": (int(cx), int(cy)),
            "width": int(w),
            "height": int(h),
            "offset_x": offset_x,
            "offset_y": offset_y,
            "base_step_deg": self._step(offset_x, BASE_SIGN),
            "wrist_step_deg": self._step(offset_y, WRIST_SIGN),
        }

    @staticmethod
    def _step(offset, sign):
        if abs(offset) < DEADBAND:
            return 0.0
        return sign * max(-MAX_STEP_DEG, min(MAX_STEP_DEG,
                                             offset * MAX_STEP_DEG))


def track_and_recognize(frame, tracker, recognizer, tracking=None):
    """One frame -> where the face is + who it is, together.

    Returns {"tracking": tracker dict or None, "people": recognizer
    list, "person": the tracked person}. Make tracker/recognizer once
    and reuse them - making new ones reloads the models, which is slow.
    """
    if tracking is None:
        tracking = tracker.track(frame)
    people = recognizer.recognize(frame)

    # The tracked person is the recognized face nearest the tracked
    # center (the tracker follows the biggest face).
    person = None
    if tracking and people:
        cx, cy = tracking["center"]
        person = min(people, key=lambda p: (
            (p["box"][0] + p["box"][2] / 2 - cx) ** 2 +
            (p["box"][1] + p["box"][3] / 2 - cy) ** 2))
    elif people:
        person = people[0]
    return {"tracking": tracking, "people": people, "person": person}


def main():
    args = [a for a in sys.argv[1:]
            if a not in ("--show", "--recognize")]
    show = "--show" in sys.argv
    recognize = "--recognize" in sys.argv
    cam = open_camera(args[0] if args else None)
    stream = cam.stream()
    tracker = FaceTracker()
    # Only load the recognizer when asked - without it the tracker
    # is lighter and faster, and needs no known_faces/models for SFace.
    recognizer = None
    if recognize:
        try:
            from robot_ai.utils.face_recognizer import FaceRecognizer
        except ImportError:
            from face_recognizer import FaceRecognizer
        recognizer = FaceRecognizer()
    person = None          # who the tracked face is, checked 1x/second
    last_recognize = 0.0
    last_count = 0
    last_print = time.time()
    frames_done = 0
    waiting_since = time.time()
    warned = False
    print("Tracking. Ctrl+C to stop.")

    try:
        while True:
            jpeg, _, count = stream.latest()
            if jpeg is None or count == last_count:
                # Say something instead of hanging silently forever.
                if not warned and time.time() - waiting_since > 3:
                    print("No stream frames yet. Check the camera page "
                          "opens in the browser and the stream shows "
                          "there - if the page works but no stream, "
                          "the firmware stream server is the problem.")
                    warned = True
                time.sleep(0.005)   # no new frame yet
                continue
            waiting_since = time.time()
            warned = False
            last_count = count

            frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8),
                                 cv2.IMREAD_COLOR)
            if frame is None:
                continue
            result = tracker.track(frame)
            frames_done += 1

            # Recognition is the expensive part, so run it once a
            # second, not every frame. Tracking stays every frame.
            now = time.time()
            if recognizer and result and now - last_recognize >= 1.0:
                last_recognize = now
                combined = track_and_recognize(frame, tracker, recognizer,
                                               tracking=result)
                person = combined["person"]

            if now - last_print >= 1.0:
                fps = frames_done / (now - last_print)
                frames_done = 0
                last_print = now
                if result:
                    who = (f"{person['name']} ({person['score']:.2f}) | "
                           if person else "")
                    print(f"{fps:.0f} fps | {who}face center {result['center']} "
                          f"offset x {result['offset_x']:+.2f} "
                          f"y {result['offset_y']:+.2f} | "
                          f"nudge base {result['base_step_deg']:+.1f} deg, "
                          f"wrist {result['wrist_step_deg']:+.1f} deg")
                else:
                    print(f"{fps:.0f} fps | no face")

            if show:
                if result:
                    cx, cy = result["center"]
                    cv2.circle(frame, (cx, cy), 6, (0, 255, 0), -1)
                    if person:
                        cv2.putText(frame, person["name"], (cx - 30, cy - 15),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                                    (0, 255, 0), 2)
                cv2.imshow("Skye face tracker", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        cam.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()