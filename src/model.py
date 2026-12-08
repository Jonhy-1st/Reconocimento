from pathlib import Path
import os
import threading

import cv2
import numpy as np

from src.face_detection import FaceNotFoundError


class FaceEmbedder:
    """Detecta y alinea con YuNet; extrae características con FaceNet/TensorFlow."""

    def __init__(self, model_dir: str | Path = "models"):
        directory = Path(model_dir)
        detector = directory / "face_detection_yunet_2023mar.onnx"
        recognizer = directory / "20180402-114759" / "20180402-114759-weights.h5"
        missing = [str(path) for path in (detector, recognizer) if not path.is_file()]
        if missing:
            raise RuntimeError("Faltan archivos del modelo: " + ", ".join(missing) + ". Consulta README_USO.md para descargarlos.")
        os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
        from keras_facenet import FaceNet
        self._detector = cv2.FaceDetectorYN.create(str(detector), "", (320, 320))
        self._recognizer = FaceNet(cache_folder=str(directory))
        self._lock = threading.Lock()

    def extract(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if image is None or image.size == 0:
            raise ValueError("La imagen está vacía.")
        height, width = image.shape[:2]
        with self._lock:
            self._detector.setInputSize((width, height))
            _, faces = self._detector.detect(image)
            if faces is None or len(faces) == 0:
                raise FaceNotFoundError("No se detectó un rostro. Pruebe con una foto frontal y bien iluminada.")
            face = max(faces, key=lambda row: float(row[2] * row[3]))
            landmarks = np.asarray(face[4:14], dtype=np.float32).reshape(5, 2)
            target = np.array([[38.2946, 51.6963], [73.5318, 51.5014],
                               [56.0252, 71.7366], [41.5493, 92.3655],
                               [70.7299, 92.2041]], dtype=np.float32) * (160 / 112)
            transform, _ = cv2.estimateAffinePartial2D(landmarks, target, method=cv2.LMEDS)
            if transform is None:
                raise ValueError("No se pudo alinear el rostro detectado.")
            aligned = cv2.warpAffine(image, transform, (160, 160))
            rgb = cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB)
            vector = self._recognizer.embeddings([rgb])[0].reshape(-1)
        norm = np.linalg.norm(vector)
        if not np.isfinite(norm) or norm == 0:
            raise ValueError("No se pudo calcular una representación válida.")
        return aligned, (vector / norm).astype(np.float32)
