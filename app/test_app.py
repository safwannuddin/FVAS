"""
Tests for the FVAS Flask app.
Run from the project folder:   python -m unittest app/test_app.py -v
"""
import io
import os
import sys
import base64
import tempfile
import unittest

import numpy as np
import pandas as pd
from PIL import Image

APP_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(APP_DIR)
sys.path.insert(0, APP_DIR)

import importlib.util                        # noqa: E402

# load app/app.py by path (the folder is also called "app", so a plain "import app" picks up the folder)
_spec = importlib.util.spec_from_file_location("fvas_app", os.path.join(APP_DIR, "app.py"))
fvas_app = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fvas_app)

SPLIT_CSV = os.path.join(BASE_DIR, "data_split.csv")
HAVE_DATA = os.path.exists(os.path.join(BASE_DIR, "data"))


def to_bytes(img, fmt="PNG"):
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def notebook_load_image(path, size=128):
    """copy of load_image() from notebook section 4.3"""
    with Image.open(path) as im:
        im.draft('RGB', (size * 2, size * 2))
        im = im.convert('RGB')
        im = im.resize((size, size), Image.BILINEAR)
        return np.asarray(im, dtype=np.uint8)


def test_images(n_per_class):
    s = pd.read_csv(SPLIT_CSV)
    s = s[s["split"] == "test"]
    s["filepath"] = s["filepath"].str.replace("\\", "/", regex=False).map(lambda p: os.path.join(BASE_DIR, *p.split("/")))
    return s.groupby("label").sample(n=n_per_class, random_state=0)


class FVASAppTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        fvas_app.LOG_PATH = os.path.join(cls.tmp.name, "predictions.csv")   # don't touch the real log
        cls.client = fvas_app.app.test_client()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def post_image(self, data, explain=False):
        url = "/predict?explain=1" if explain else "/predict"
        return self.client.post(url, data={"image": (io.BytesIO(data), "test.png")},
                                content_type="multipart/form-data")

    # ---------- basic endpoints ----------
    def test_health(self):
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.get_json()["classes"], ["glasses", "hand", "mask", "none", "other", "sunglasses"])

    def test_index_page(self):
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn(b"FVAS", r.data)

    # ---------- bad input ----------
    def test_no_image(self):
        self.assertEqual(self.client.post("/predict").status_code, 400)

    def test_not_an_image(self):
        r = self.post_image(b"this is not an image")
        self.assertEqual(r.status_code, 400)

    # ---------- quality checks ----------
    def test_tiny_image_needs_retake(self):
        img = Image.fromarray(np.random.RandomState(0).randint(0, 255, (40, 40, 3), dtype=np.uint8))
        r = self.post_image(to_bytes(img)).get_json()
        self.assertEqual(r["status"], "retake")
        self.assertTrue(any("too small" in p for p in r["quality"]["problems"]))

    def test_dark_image_needs_retake(self):
        img = Image.fromarray(np.full((200, 200, 3), 8, dtype=np.uint8))
        r = self.post_image(to_bytes(img)).get_json()
        self.assertEqual(r["status"], "retake")
        self.assertIn("image too dark", r["quality"]["problems"])

    # ---------- real images ----------
    @unittest.skipUnless(HAVE_DATA, "dataset folder not found")
    def test_preprocessing_matches_notebook(self):
        path = test_images(1).iloc[0]["filepath"]
        with open(path, "rb") as f:
            arr_app = fvas_app.predictor.preprocess(fvas_app.predictor.open_image(f.read()))
        np.testing.assert_array_equal(arr_app, notebook_load_image(path))

    @unittest.skipUnless(HAVE_DATA, "dataset folder not found")
    def test_predictions_on_test_images(self):
        sample = test_images(20)
        correct, statuses = 0, []
        for _, row in sample.iterrows():
            with open(row["filepath"], "rb") as f:
                r = self.post_image(f.read())
            self.assertEqual(r.status_code, 200)
            res = r.get_json()
            self.assertAlmostEqual(sum(res["probabilities"].values()), 1.0, places=2)
            statuses.append(res["status"])
            correct += res["label"] == row["label"]
        acc = correct / len(sample)
        print(f"\n  accuracy on {len(sample)} test images (20 per class): {acc:.3f} | statuses: "
              f"{pd.Series(statuses).value_counts().to_dict()}")
        self.assertGreaterEqual(acc, 0.80)

    @unittest.skipUnless(HAVE_DATA, "dataset folder not found")
    def test_webcam_json_and_gradcam(self):
        path = test_images(1).iloc[0]["filepath"]
        img = Image.open(path).convert("RGB")
        data_url = "data:image/jpeg;base64," + base64.b64encode(to_bytes(img, "JPEG")).decode()
        r = self.client.post("/predict?explain=1", json={"image": data_url})
        self.assertEqual(r.status_code, 200)
        res = r.get_json()
        self.assertTrue(res["gradcam_png"].startswith("data:image/png;base64,"))

    def test_stats_after_predictions(self):
        img = Image.fromarray(np.full((200, 200, 3), 120, dtype=np.uint8))
        self.post_image(to_bytes(img))
        s = self.client.get("/stats").get_json()
        self.assertGreaterEqual(s["total"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
