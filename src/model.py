import numpy as np


class FaceEmbedder:
    """Embeddings de MobileNetV2 ImageNet; extractor genérico, no de identidad."""

    def __init__(self):
        try:
            import tensorflow as tf
        except ImportError as exc:
            raise RuntimeError("Instale TensorFlow desde requirements.txt.") from exc
        self._model = tf.keras.applications.MobileNetV2(
            input_shape=(160, 160, 3), include_top=False, weights="imagenet", pooling="avg"
        )

    def embed(self, normalized_rgb: np.ndarray) -> np.ndarray:
        image = np.asarray(normalized_rgb, dtype=np.float32)
        if image.shape != (160, 160, 3):
            raise ValueError("El extractor espera una imagen RGB normalizada de 160 × 160.")
        batch = image[None, ...]
        # La entrada ya está en [-1, 1], el rango que espera MobileNetV2.
        vector = self._model(batch, training=False).numpy().reshape(-1)
        norm = np.linalg.norm(vector)
        if not np.isfinite(norm) or norm == 0:
            raise ValueError("No se pudo calcular una representación válida.")
        return (vector / norm).astype(np.float32)
