import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.database import FaceDatabase
from src.face_comparison import best_match, cosine_similarity, similarity_percent
from src.face_detection import FaceNotFoundError, detect_face
from src.image_processing import decode_image, prepare_face


class CoreTests(unittest.TestCase):
    def test_comparison(self):
        a = np.array([1, 0], dtype=np.float32)
        b = np.array([0, 1], dtype=np.float32)
        self.assertAlmostEqual(cosine_similarity(a, a), 1.0)
        self.assertAlmostEqual(similarity_percent(a, a), 100.0)
        self.assertAlmostEqual(similarity_percent(a, b), 50.0)
        self.assertIsNone(best_match(a, [("other", b)], 0.72))
        self.assertEqual(best_match(a, [("same", a)], 0.72)[0], "same")

    def test_invalid_comparison_inputs(self):
        with self.assertRaises(ValueError):
            cosine_similarity(np.array([1]), np.array([1, 2]))
        with self.assertRaises(ValueError):
            best_match(np.array([1]), [], 2.0)

    def test_image_preprocessing(self):
        import cv2
        image = np.full((80, 100, 3), 255, dtype=np.uint8)
        prepared = prepare_face(image)
        self.assertEqual(prepared.shape, (160, 160, 3))
        self.assertEqual(prepared.dtype, np.float32)
        self.assertTrue(np.all(prepared <= 1) and np.all(prepared >= -1))
        with self.assertRaises(ValueError):
            prepare_face(np.empty((0, 0, 3), dtype=np.uint8))

    def test_image_decode_and_detection_failures(self):
        with self.assertRaises(ValueError):
            decode_image(b"")
        with self.assertRaises(ValueError):
            decode_image(b"not an image")
        with self.assertRaises(FaceNotFoundError):
            detect_face(np.zeros((200, 200, 3), dtype=np.uint8))

    def test_database_lifecycle(self):
        with tempfile.TemporaryDirectory() as folder:
            db = FaceDatabase(Path(folder) / "records.sqlite3")
            record_id = db.add_person([np.array([1, 0], dtype=np.float32), np.array([0, 1], dtype=np.float32)])
            self.assertEqual(db.list_records(), [(record_id, 2)])
            self.assertEqual(len(db.embeddings()), 2)
            self.assertTrue(db.delete_person(record_id))
            self.assertFalse(db.delete_person(record_id))
            self.assertEqual(db.embeddings(), [])

    def test_database_rejects_incompatible_models(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "records.sqlite3"
            old = FaceDatabase(path)
            old.add_person([np.array([1, 0], dtype=np.float32)])
            with self.assertRaises(ValueError):
                FaceDatabase(path, model_id="sface")
            new_path = Path(folder) / "new.sqlite3"
            FaceDatabase(new_path, model_id="sface")
            FaceDatabase(new_path, model_id="sface")
            with self.assertRaises(ValueError):
                FaceDatabase(new_path, model_id="other")


if __name__ == "__main__":
    unittest.main()
