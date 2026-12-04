"""
Model loading, preprocessing, image-quality checks, prediction and Grad-CAM
for the FVAS e-gate app. Preprocessing is identical to the notebook (section 4.3).
"""
import io
import json
import os
import time
import base64

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
from matplotlib import cm
import tensorflow as tf
from tensorflow import keras

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.keras")
CLASSES_PATH = os.path.join(BASE_DIR, "models", "class_names.json")

IMG_SIZE = 128
CONF_THRESHOLD = 0.70        # below this the passenger is sent to an officer (notebook 6.8)
MIN_SIDE = 64                # same rule as data cleaning (notebook 4.1)
BLUR_THRESHOLD = 30.0        # variance of Laplacian; rejects ~2% of normal photos, ~70% of very blurry ones
DARK_THRESHOLD = 25.0        # mean pixel value (0-255)
BRIGHT_THRESHOLD = 235.0

BASE_LAYER = "mobilenetv2_1.00_128"
GRADCAM_LAYER = "block_13_expand_relu"

INSTRUCTIONS = {
    "none": "Face clear - please proceed.",
    "glasses": "Please remove your glasses and look at the camera.",
    "sunglasses": "Please remove your sunglasses.",
    "mask": "Please remove your face mask.",
    "hand": "Please move your hand away from your face.",
    "other": "Please remove the item covering your face.",
}


class EGatePredictor:
    def __init__(self, model_path=MODEL_PATH, classes_path=CLASSES_PATH):
        self.model = keras.models.load_model(model_path)
        with open(classes_path) as f:
            self.class_names = json.load(f)
        base = self.model.get_layer(BASE_LAYER)
        self.feat_model = keras.Model(base.input, [base.get_layer(GRADCAM_LAYER).output, base.output])
        # warm-up so the first passenger isn't slow
        self.model(np.zeros((1, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32), training=False)

    # ---------- preprocessing ----------
    @staticmethod
    def open_image(file_bytes):
        """open uploaded bytes with PIL; the real format comes from the file content, not the extension"""
        im = Image.open(io.BytesIO(file_bytes))
        im.load()
        return im

    @staticmethod
    def preprocess(im):
        """same steps as load_image() in the notebook: draft -> RGB -> 128x128 bilinear -> uint8"""
        im = im.copy()
        im.draft("RGB", (IMG_SIZE * 2, IMG_SIZE * 2))
        im = im.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        return np.asarray(im, dtype=np.uint8)

    # ---------- quality checks ----------
    @staticmethod
    def blur_score(arr):
        grey = arr.astype(np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
        lap = grey[:-2, 1:-1] + grey[2:, 1:-1] + grey[1:-1, :-2] + grey[1:-1, 2:] - 4 * grey[1:-1, 1:-1]
        return float(lap.var())

    def quality_check(self, im, arr):
        problems = []
        if min(im.size) < MIN_SIDE:
            problems.append(f"image too small ({im.size[0]}x{im.size[1]} px)")
        blur = self.blur_score(arr)
        if blur < BLUR_THRESHOLD:
            problems.append("image too blurry")
        brightness = float(arr.mean())
        if brightness < DARK_THRESHOLD:
            problems.append("image too dark")
        elif brightness > BRIGHT_THRESHOLD:
            problems.append("image too bright")
        return {"ok": not problems, "problems": problems,
                "blur_score": round(blur, 1), "brightness": round(brightness, 1),
                "original_size": list(im.size)}

    # ---------- prediction ----------
    def predict(self, file_bytes, explain=False):
        im = self.open_image(file_bytes)
        arr = self.preprocess(im)
        quality = self.quality_check(im, arr)

        t0 = time.perf_counter()
        probs = self.model(arr[None].astype(np.float32), training=False).numpy()[0]
        latency_ms = (time.perf_counter() - t0) * 1000

        k = int(probs.argmax())
        label, conf = self.class_names[k], float(probs[k])

        if not quality["ok"]:
            status = "retake"
            message = "Please look at the camera again - " + ", ".join(quality["problems"]) + "."
        elif conf < CONF_THRESHOLD:
            status = "officer"
            message = "Please wait - an officer will assist you."
        elif label == "none":
            status = "proceed"
            message = INSTRUCTIONS[label]
        else:
            status = "action"
            message = INSTRUCTIONS[label]

        result = {
            "status": status,
            "message": message,
            "label": label,
            "confidence": round(conf, 4),
            "probabilities": {c: round(float(p), 4) for c, p in zip(self.class_names, probs)},
            "latency_ms": round(latency_ms, 1),
            "quality": quality,
            "threshold": CONF_THRESHOLD,
        }
        if explain:
            result["gradcam_png"] = self.gradcam_overlay(arr)
        return result

    # ---------- Grad-CAM ----------
    def gradcam(self, arr):
        x = tf.convert_to_tensor(arr[None].astype(np.float32))
        with tf.GradientTape() as tape:
            h = self.model.get_layer("preprocess")(x)
            fmap, base_out = self.feat_model(h, training=False)
            preds = self.model.get_layer("head")(self.model.get_layer("gap")(base_out))
            cls = int(tf.argmax(preds[0]))
            score = preds[:, cls]
        grads = tape.gradient(score, fmap)
        weights = tf.reduce_mean(grads, axis=(0, 1, 2))
        cam = tf.nn.relu(tf.reduce_sum(fmap[0] * weights, axis=-1))
        cam = cam / (tf.reduce_max(cam) + 1e-8)
        return tf.image.resize(cam[..., None], (IMG_SIZE, IMG_SIZE)).numpy()[..., 0]

    def gradcam_overlay(self, arr):
        cam = self.gradcam(arr)
        heat = (cm.jet(cam)[..., :3] * 255).astype(np.uint8)
        overlay = (0.55 * arr + 0.45 * heat).astype(np.uint8)
        img = Image.fromarray(overlay).resize((256, 256), Image.BILINEAR)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
