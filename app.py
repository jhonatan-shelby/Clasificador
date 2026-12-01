"""Flask web application for YOLOv8 waste material detection and analysis."""

import base64
import os
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request, send_from_directory

from waste_detector import analyze_image_bgr, get_training_reference, load_model

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "runs" / "detect" / "waste_detector" / "weights" / "best.pt"
TEST_IMAGES_DIR = PROJECT_ROOT / "data" / "yolo_dataset" / "images" / "test"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # 25 MB upload limit

_MODEL = None
_MODEL_PATH = Path(os.environ.get("WASTE_MODEL_PATH", str(DEFAULT_MODEL_PATH)))
_TRAINING_REF = get_training_reference(PROJECT_ROOT)


def get_model():
    """Lazily load the trained YOLO model on first request."""
    global _MODEL
    if _MODEL is None:
        _MODEL = load_model(_MODEL_PATH)
    return _MODEL


def _decode_image_from_request():
    """Decode an OpenCV BGR image from multipart file upload or base64 JSON payload."""
    if "image" in request.files:
        file_storage = request.files["image"]
        raw_bytes = file_storage.read()
        if not raw_bytes:
            return None, "El archivo de imagen está vacío."
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return None, "No se pudo decodificar la imagen subida."
        return img, None

    payload = request.get_json(silent=True) or {}
    image_b64 = payload.get("image")
    if not image_b64:
        return None, "No se recibió ninguna imagen."

    if "," in image_b64:
        image_b64 = image_b64.split(",", 1)[1]

    try:
        raw_bytes = base64.b64decode(image_b64)
    except Exception:
        return None, "Formato base64 inválido."

    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return None, "No se pudo decodificar la imagen."
    return img, None


def _encode_jpeg_data_url(image_bgr, max_dim=1280, quality=85):
    """Resize large images for fast web display and encode as JPEG data URL."""
    h, w = image_bgr.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        image_bgr = cv2.resize(
            image_bgr,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    ok, buf = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return None
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


@app.route("/")
def index():
    """Serve the main single-page web interface."""
    return render_template("index.html")


@app.route("/api/model-info")
def model_info():
    """Return loaded model status and training reference metrics."""
    model = get_model()
    return jsonify(
        {
            "model_loaded": model is not None,
            "model_path": str(_MODEL_PATH.relative_to(PROJECT_ROOT))
            if _MODEL_PATH.is_relative_to(PROJECT_ROOT)
            else str(_MODEL_PATH),
            "training_reference": _TRAINING_REF,
        }
    )


@app.route("/api/samples")
def list_samples():
    """Return a small list of test dataset images for quick evaluation."""
    if not TEST_IMAGES_DIR.exists():
        return jsonify({"samples": []})
    files = sorted(
        f.name
        for f in TEST_IMAGES_DIR.iterdir()
        if f.is_file() and f.suffix.lower() in (".jpg", ".jpeg", ".png")
    )[:8]
    return jsonify({"samples": files})


@app.route("/api/samples/<path:filename>")
def get_sample(filename):
    """Serve a sample image from the test dataset directory."""
    safe_name = Path(filename).name
    if not TEST_IMAGES_DIR.exists() or not (TEST_IMAGES_DIR / safe_name).is_file():
        return jsonify({"error": "Imagen de muestra no encontrada."}), 404
    return send_from_directory(TEST_IMAGES_DIR, safe_name)


@app.route("/api/analyze", methods=["POST"])
def analyze():
    """Run per-object YOLO detection and return classification distributions."""
    model = get_model()
    if model is None:
        return (
            jsonify(
                {
                    "error": "Modelo YOLO no encontrado. Ejecuta train_waste_detector.py primero."
                }
            ),
            503,
        )

    image_bgr, err = _decode_image_from_request()
    if err:
        return jsonify({"error": err}), 400

    payload = request.get_json(silent=True) or {}
    raw_conf = request.form.get("conf", payload.get("conf", 0.25))
    raw_iou = request.form.get("iou", payload.get("iou", 0.45))
    include_images = str(
        request.form.get("include_images", payload.get("include_images", "true"))
    ).lower() in ("1", "true", "yes")

    try:
        conf = max(0.05, min(0.95, float(raw_conf)))
        iou = max(0.05, min(0.95, float(raw_iou)))
    except (TypeError, ValueError):
        conf, iou = 0.25, 0.45

    analysis = analyze_image_bgr(
        model,
        image_bgr,
        conf=conf,
        iou=iou,
        draw_boxes=include_images,
    )

    response = {
        "image_size": analysis["image_size"],
        "detections": analysis["detections"],
        "summary": analysis["summary"],
        "inference_ms": analysis["inference_ms"],
        "training_reference": _TRAINING_REF,
    }

    if include_images:
        response["original_image"] = _encode_jpeg_data_url(image_bgr)
        response["annotated_image"] = _encode_jpeg_data_url(analysis["annotated_bgr"])

    return jsonify(response)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run Flask web UI for waste detection")
    parser.add_argument("--host", default="0.0.0.0", help="Host address")
    parser.add_argument("--port", type=int, default=5000, help="Port number")
    parser.add_argument("--model", type=str, default=None, help="Path to YOLO weights")
    args = parser.parse_args()

    if args.model:
        _MODEL_PATH = Path(args.model)

    get_model()
    app.run(host=args.host, port=args.port, debug=False, threaded=True)
