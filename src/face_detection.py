from pathlib import Path

import cv2
import numpy as np


class FaceNotFoundError(ValueError):
    """No se detectó ningún rostro frontal en la imagen."""


def detect_face(image: np.ndarray) -> np.ndarray:
    """Detecta el rostro frontal de mayor área y devuelve el recorte BGR."""
    if image is None or image.size == 0:
        raise ValueError("La imagen está vacía.")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(str(cascade_path))
    if detector.empty():
        raise RuntimeError(f"No se pudo cargar el detector OpenCV: {cascade_path}")
    boxes = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
    if len(boxes) == 0:
        raise FaceNotFoundError("No se detectó un rostro. Pruebe con una foto frontal y bien iluminada.")
    x, y, width, height = max(boxes, key=lambda box: int(box[2]) * int(box[3]))
    return image[y:y + height, x:x + width].copy()
