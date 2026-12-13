"""Small CPU face recognizer for Skye: YuNet finds faces, SFace names them.

Known people are just photos in a folder, one subfolder per person:
    known_faces/
        Farhat/photo1.jpg
        Ali/photo1.jpg

Then:
    recognizer = FaceRecognizer()   # models/ and known_faces/ next to this file
    people = recognizer.recognize("camera_frame.jpg")   # or a BGR numpy frame
    people = recognizer.recognize_with_camera()         # photo from the ESP32

If known_faces/ does not exist yet, it gets made. Later, when Skye learns
a new face, the photo can go straight in there as known_faces/<name>/.
"""

from pathlib import Path
import os

# OpenCV 5 prints a harmless DNN warning when the models load. Keep only
# real errors. This has to be set before cv2 is imported.
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")

import cv2
import numpy as np

from robot_ai.utils.camera import open_camera, capture_image


class FaceRecognizer:
    def __init__(self, model_dir=None, known_dir=None, threshold=0.45):
        # No paths given means models/ and known_faces/ next to this file,
        # which is where they live in utils/. So FaceRecognizer() just works
        # no matter what folder Skye was started from.
        here = Path(__file__).parent
        model_dir = Path(model_dir) if model_dir else here / "models"
        self.known_dir = Path(known_dir) if known_dir else here / "known_faces"
        self.threshold = threshold

        # YuNet only finds faces. SFace turns a found face into numbers.
        self.detector = cv2.FaceDetectorYN.create(
            str(model_dir / "face_detection_yunet_2023mar.onnx"), "", (320, 320),
            score_threshold=0.85,
        )
        self.recognizer = cv2.FaceRecognizerSF.create(
            str(model_dir / "face_recognition_sface_2021dec.onnx"), ""
        )

        self.known = []  # [(name, embedding), ...]
        self.ser = None  # camera connection, opened on the first look
        self.load_known_faces(self.known_dir)

    def load_known_faces(self, known_dir):
        known_dir = Path(known_dir)
        self.known_dir = known_dir
        self.known = []  # start fresh, so reloading after learning is safe

        # No known_faces folder yet? Make it, so Skye starts with nobody
        # known instead of crashing, and learned faces have a home later.
        if not known_dir.exists():
            known_dir.mkdir(parents=True)
            print(f"Made {known_dir} - Skye does not know any faces yet")
            return
        if not known_dir.is_dir():
            raise ValueError(f"{known_dir} is a file, not a folder")

        # A few photos per person works much better than only one.
        for person_dir in sorted(known_dir.iterdir()):
            if not person_dir.is_dir():
                continue
            for photo in sorted(person_dir.iterdir()):
                image = cv2.imread(str(photo))
                if image is None:
                    continue
                faces = self._faces(image)
                if len(faces) == 1:
                    self.known.append((person_dir.name, self._embedding(image, faces[0])))

    def recognize(self, image):
        """image: a file path or an OpenCV BGR frame. Returns a list of people."""
        if isinstance(image, (str, Path)):
            image = cv2.imread(str(image))
            if image is None:
                raise ValueError("Could not read that image")

        people = []
        for face in self._faces(image):
            embedding = self._embedding(image, face)
            name, score = "unknown", 0.0

            # Cosine score: higher means more alike. OpenCV suggests 0.363
            # as the same-person line; 0.45 is a little stricter for Skye.
            for known_name, known_embedding in self.known:
                match = self.recognizer.match(
                    embedding, known_embedding, cv2.FaceRecognizerSF_FR_COSINE
                )
                if match > score:
                    name, score = known_name, float(match)

            if score < self.threshold:
                name = "unknown"

            x, y, w, h = [int(v) for v in face[:4]]
            people.append({
                "name": name,
                "score": round(score, 3),
                "box": (x, y, w, h),
                "confidence": round(float(face[-1]), 3),
            })
        return people

    def recognize_with_camera(self):
        """Take a photo with the ESP32 camera and recognize who is in it."""
        # Open the camera once and keep it, reopening every look is slow
        # and can reset the ESP32.
        if self.ser is None:
            self.ser = open_camera()

        try:
            image = capture_image(self.ser)
        except Exception:
            self.ser = None  # broken connection, reopen on the next look
            raise

        if image is None:
            return []

        # Camera gives PIL (RGB), recognize() wants OpenCV (BGR).
        frame = cv2.cvtColor(np.array(image.convert("RGB")),
                             cv2.COLOR_RGB2BGR)
        return self.recognize(frame)

    def _faces(self, image):
        # Keep it light on CPU: never detect on a huge frame.
        height, width = image.shape[:2]
        scale = min(1.0, 640 / width)
        small = cv2.resize(image, (int(width * scale), int(height * scale))) \
            if scale < 1 else image

        self.detector.setInputSize((small.shape[1], small.shape[0]))
        _, faces = self.detector.detect(small)
        if faces is None:
            return []

        faces = np.asarray(faces, dtype=np.float32)
        if scale < 1:
            faces[:, :14] /= scale  # put boxes/landmarks back in full-size pixels
        return list(faces)

    def _embedding(self, image, face):
        aligned = self.recognizer.alignCrop(image, face)
        return self.recognizer.feature(aligned)


if __name__ == "__main__":
    import sys

    # After sourcing the workspace:
    # python3 -m robot_ai.utils.face_recognizer            -> ESP32 camera
    # python3 -m robot_ai.utils.face_recognizer camera     -> same thing
    # python3 -m robot_ai.utils.face_recognizer photo.jpg  -> one image
    # Old way still works too, with models/known_faces given:
    # python3 -m robot_ai.utils.face_recognizer models known_faces camera
    args = sys.argv[1:]

    if len(args) == 3:
        recognizer = FaceRecognizer(args[0], args[1])
        target = args[2]
    elif len(args) <= 1:
        recognizer = FaceRecognizer()
        target = args[0] if args else "camera"
    else:
        print(__doc__)
        sys.exit(1)

    if target == "camera":
        print(recognizer.recognize_with_camera())
    else:
        print(recognizer.recognize(target))
