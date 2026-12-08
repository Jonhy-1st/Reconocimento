import os
import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path

import numpy as np


class FaceDatabase:
    """Almacena IDs opacos y embeddings; no guarda imágenes ni nombres."""

    def __init__(self, path: str | Path | None = None, model_id: str | None = None):
        self.path = Path(path or os.environ.get("FACE_DB_PATH", "data/records_facenet.sqlite3" if model_id else "data/records.sqlite3"))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as conn:
            if model_id:
                tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                if "model_metadata" not in tables and "embeddings" in tables and conn.execute("SELECT 1 FROM embeddings LIMIT 1").fetchone():
                    raise ValueError("La base contiene vectores de otro modelo. Usa una base nueva y vuelve a registrar las fotos.")
                conn.execute("CREATE TABLE IF NOT EXISTS model_metadata (model_id TEXT NOT NULL)")
                stored = conn.execute("SELECT model_id FROM model_metadata LIMIT 1").fetchone()
                if stored and stored[0] != model_id:
                    raise ValueError("La base pertenece a otro modelo facial. Usa una base nueva.")
                if not stored:
                    conn.execute("INSERT INTO model_metadata(model_id) VALUES (?)", (model_id,))
            conn.execute("CREATE TABLE IF NOT EXISTS records (id TEXT PRIMARY KEY, consent_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)")
            conn.execute("CREATE TABLE IF NOT EXISTS embeddings (record_id TEXT NOT NULL REFERENCES records(id) ON DELETE CASCADE, vector BLOB NOT NULL, dimension INTEGER NOT NULL)")
            conn.execute("CREATE TABLE IF NOT EXISTS labels (record_id TEXT PRIMARY KEY REFERENCES records(id) ON DELETE CASCADE, name TEXT NOT NULL)")

    def _connect(self):
        conn = sqlite3.connect(self.path)
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    @contextmanager
    def _connection(self):
        conn = self._connect()
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def add_person(self, vectors: list[np.ndarray], name: str = "") -> str:
        if not vectors:
            raise ValueError("Se requiere al menos una fotografía procesada.")
        arrays = [np.asarray(v, dtype=np.float32).ravel() for v in vectors]
        if any(a.size == 0 or not np.all(np.isfinite(a)) for a in arrays) or len({a.size for a in arrays}) != 1:
            raise ValueError("Los embeddings deben ser finitos y tener dimensiones iguales.")
        record_id = f"persona_{uuid.uuid4().hex[:12]}"
        with self._connection() as conn:
            conn.execute("INSERT INTO records(id) VALUES (?)", (record_id,))
            if name.strip():
                conn.execute("INSERT INTO labels(record_id, name) VALUES (?, ?)", (record_id, name.strip()))
            conn.executemany("INSERT INTO embeddings(record_id, vector, dimension) VALUES (?, ?, ?)",
                             [(record_id, a.tobytes(), a.size) for a in arrays])
        return record_id

    def list_records(self) -> list[tuple[str, int]]:
        with self._connection() as conn:
            return conn.execute("SELECT records.id, COUNT(embeddings.rowid) FROM records LEFT JOIN embeddings ON records.id=embeddings.record_id GROUP BY records.id ORDER BY records.id").fetchall()

    def labels(self) -> dict[str, str]:
        with self._connection() as conn:
            return dict(conn.execute("SELECT record_id, name FROM labels").fetchall())

    def embeddings(self) -> list[tuple[str, np.ndarray]]:
        with self._connection() as conn:
            rows = conn.execute("SELECT record_id, vector, dimension FROM embeddings ORDER BY record_id").fetchall()
        return [(record_id, np.frombuffer(blob, dtype=np.float32, count=dimension).copy())
                for record_id, blob, dimension in rows]

    def delete_person(self, record_id: str) -> bool:
        with self._connection() as conn:
            cursor = conn.execute("DELETE FROM records WHERE id=?", (record_id,))
            return cursor.rowcount > 0
