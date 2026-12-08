import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, ConfusionMatrixDisplay)

from src.face_comparison import cosine_similarity
from src.face_detection import detect_face
from src.image_processing import decode_image, prepare_face
from src.model import FaceEmbedder


def evaluate(pairs_csv: str, threshold: float, output: str = "confusion_matrix.png"):
    embedder, y_true, y_pred = FaceEmbedder(), [], []
    base = Path(pairs_csv).resolve().parent
    with open(pairs_csv, newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            left, right = [(base / row[key]).read_bytes() for key in ("image_a", "image_b")]
            a = embedder.embed(prepare_face(detect_face(decode_image(left))))
            b = embedder.embed(prepare_face(detect_face(decode_image(right))))
            label = int(row["same"])
            if label not in (0, 1):
                raise ValueError("La columna same solo admite 0 o 1.")
            y_true.append(label)
            y_pred.append(int(cosine_similarity(a, b) >= threshold))
    if not y_true:
        raise ValueError("El CSV no contiene pares para evaluar.")
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    print(f"Pares evaluados: {len(y_true)}")
    print(f"Precisión: {precision_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"Recall:    {recall_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"F1-score:  {f1_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"Exactitud: {accuracy_score(y_true, y_pred):.4f}")
    print(f"Falsos positivos: {matrix[0, 1]} | falsos negativos: {matrix[1, 0]}")
    ConfusionMatrixDisplay(matrix, display_labels=["distintas", "iguales"]).plot(values_format="d")
    plt.tight_layout()
    plt.savefig(output, dpi=150)
    print(f"Matriz guardada en: {output}")
    return matrix


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evalúa pares de fotos autorizadas.")
    parser.add_argument("--pairs", required=True, help="CSV image_a,image_b,same")
    parser.add_argument("--threshold", type=float, default=0.72)
    parser.add_argument("--output", default="confusion_matrix.png")
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold debe estar entre 0 y 1")
    evaluate(args.pairs, args.threshold, args.output)
