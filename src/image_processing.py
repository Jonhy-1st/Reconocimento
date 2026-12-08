import cv2
import numpy as np


def decode_image(data: bytes) -> np.ndarray:
    """Decodifica bytes de imagen a BGR; admite distintas resoluciones."""
    if not data:
        raise ValueError("No se pudo leer el archivo como imagen.")
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise ValueError("No se pudo leer el archivo como imagen.")
    return image


def prepare_face(face_bgr: np.ndarray, size: tuple[int, int] = (160, 160)) -> np.ndarray:
    """Convierte BGR a RGB, redimensiona y normaliza a [-1, 1]."""
    if face_bgr is None or face_bgr.size == 0:
        raise ValueError("El recorte facial está vacío.")
    rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
    return resized.astype(np.float32) / 127.5 - 1.0
