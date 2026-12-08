import numpy as np


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    a, b = np.asarray(left, dtype=np.float64).ravel(), np.asarray(right, dtype=np.float64).ravel()
    if a.shape != b.shape or a.size == 0:
        raise ValueError("Los vectores deben tener la misma dimensión y no estar vacíos.")
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0 or not np.isfinite(denom):
        raise ValueError("Los vectores deben ser finitos y no nulos.")
    return float(np.clip(np.dot(a, b) / denom, -1.0, 1.0))


def similarity_percent(left: np.ndarray, right: np.ndarray) -> float:
    """Escala coseno [-1,1] a [0,100]; no es probabilidad ni confianza."""
    return (cosine_similarity(left, right) + 1.0) * 50.0


def best_match(query: np.ndarray, records: list[tuple[str, np.ndarray]], threshold: float):
    """Devuelve (ID, similitud %) si el coseno supera el umbral; si no, None."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("El umbral debe estar entre 0 y 1.")
    if not records:
        return None
    scored = [(key, similarity_percent(query, vector), cosine_similarity(query, vector))
              for key, vector in records]
    key, percent, cosine = max(scored, key=lambda item: item[2])
    return (key, percent) if cosine >= threshold else None
