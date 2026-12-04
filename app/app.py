"""
FVAS e-gate web app (Flask).

Run from the project folder:
    python app/app.py
then open http://127.0.0.1:5000
"""
import base64
import csv
import os
from datetime import datetime, timezone

from flask import Flask, jsonify, render_template, request
from PIL import UnidentifiedImageError

from predictor import EGatePredictor, CONF_THRESHOLD

APP_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_PATH = os.path.join(APP_DIR, "logs", "predictions.csv")
LOG_FIELDS = ["timestamp", "source", "status", "label", "confidence", "latency_ms", "blur_score", "brightness"]

# explicit folders, so the app works no matter where it is started from
app = Flask(__name__, template_folder=os.path.join(APP_DIR, "templates"), static_folder=os.path.join(APP_DIR, "static"))
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024      # 10 MB upload limit

predictor = EGatePredictor()


def log_prediction(result, source):
    """monitoring log: prediction metadata only - the image itself is never stored (privacy / GDPR)"""
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    new_file = not os.path.exists(LOG_PATH)
    with open(LOG_PATH, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new_file:
            w.writeheader()
        w.writerow({"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "source": source,
                    "status": result["status"],
                    "label": result["label"],
                    "confidence": result["confidence"],
                    "latency_ms": result["latency_ms"],
                    "blur_score": result["quality"]["blur_score"],
                    "brightness": result["quality"]["brightness"]})


def read_image_bytes():
    """accept a file upload (form field 'image') or a webcam frame sent as a base64 data URL"""
    if "image" in request.files and request.files["image"].filename:
        return request.files["image"].read(), "upload"
    data = request.get_json(silent=True) or {}
    if isinstance(data.get("image"), str) and "," in data["image"]:
        return base64.b64decode(data["image"].split(",", 1)[1]), "webcam"
    return None, None


@app.route("/")
def index():
    return render_template("index.html", classes=predictor.class_names, threshold=CONF_THRESHOLD)


@app.route("/health")
def health():
    return jsonify({"status": "ok", "model": "MobileNetV2", "classes": predictor.class_names,
                    "confidence_threshold": CONF_THRESHOLD})


@app.route("/predict", methods=["POST"])
def predict():
    image_bytes, source = read_image_bytes()
    if not image_bytes:
        return jsonify({"error": "no image received - send a file in the 'image' field"}), 400
    explain = request.args.get("explain", "0") == "1"
    try:
        result = predictor.predict(image_bytes, explain=explain)
    except (UnidentifiedImageError, OSError, ValueError):
        return jsonify({"error": "the file is not a readable image"}), 400
    log_prediction(result, source)
    return jsonify(result)


@app.route("/stats")
def stats():
    """simple monitoring summary from the prediction log"""
    if not os.path.exists(LOG_PATH):
        return jsonify({"total": 0})
    with open(LOG_PATH) as f:
        rows = list(csv.DictReader(f))
    total = len(rows)
    count = lambda key, val: sum(r[key] == val for r in rows)
    return jsonify({
        "total": total,
        "by_status": {s: count("status", s) for s in ["proceed", "action", "officer", "retake"]},
        "by_label": {c: count("label", c) for c in predictor.class_names},
        "officer_referral_rate": round(count("status", "officer") / total, 4) if total else 0,
        "mean_confidence": round(sum(float(r["confidence"]) for r in rows) / total, 4) if total else 0,
        "mean_latency_ms": round(sum(float(r["latency_ms"]) for r in rows) / total, 1) if total else 0,
    })


@app.errorhandler(413)
def too_large(_):
    return jsonify({"error": "image larger than 10 MB"}), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
