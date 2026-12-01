import csv
import threading
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml
from ultralytics import YOLO
from ultralytics.utils import nms

CLASS_ORDER = ["general", "plastic", "paper", "metal"]
CLASS_COLORS_BGR = {
    "general": (107, 114, 128),  # slate gray
    "plastic": (246, 130, 59),   # blue (#3b82f6 in RGB)
    "paper": (11, 158, 245),     # amber (#f59e0b in RGB)
    "metal": (129, 185, 16),     # emerald (#10b981 in RGB)
}
_INFER_LOCK = threading.Lock()


def load_model(model_path=None):
    if model_path is None:
        model_path = Path("runs/detect/waste_detector/weights/best.pt")

    model_path = Path(model_path)

    if not model_path.exists():
        print(f"Error: Model not found at {model_path}")
        print("Train the model first: python train_waste_detector.py")
        return None

    print(f"Loading model from {model_path}")
    model = YOLO(str(model_path))

    return model


def get_training_reference(project_root=None):
    """Load per-class training reference metrics and dataset distribution."""
    root = Path(project_root) if project_root else Path(__file__).resolve().parent

    metrics_candidates = [
        root / "report" / "performance_metrics.csv",
        root / "runs" / "detect" / "waste_detector" / "report" / "performance_metrics.csv",
    ]
    metrics_by_class = {
        cls_name: {"precision": 0.0, "recall": 0.0, "map50": 0.0, "map50_95": 0.0}
        for cls_name in CLASS_ORDER
    }
    overall_metrics = {"precision": 0.0, "recall": 0.0, "map50": 0.0, "map50_95": 0.0}
    metrics_source = None
    best_map50 = -1.0

    for candidate in metrics_candidates:
        if not candidate.exists():
            continue
        cand_by_class = {
            cls_name: {"precision": 0.0, "recall": 0.0, "map50": 0.0, "map50_95": 0.0}
            for cls_name in CLASS_ORDER
        }
        cand_overall = {"precision": 0.0, "recall": 0.0, "map50": 0.0, "map50_95": 0.0}
        with open(candidate, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                cls_key = row["Class"].strip()
                parsed = {
                    "precision": float(row["Precision"]),
                    "recall": float(row["Recall"]),
                    "map50": float(row["mAP@0.5"]),
                    "map50_95": float(row["mAP@0.5:0.95"]),
                }
                if cls_key == "Overall":
                    cand_overall = parsed
                elif cls_key in cand_by_class:
                    cand_by_class[cls_key] = parsed
        if cand_overall["map50"] > best_map50:
            best_map50 = cand_overall["map50"]
            metrics_by_class = cand_by_class
            overall_metrics = cand_overall
            metrics_source = str(candidate.relative_to(root))

    train_counts = Counter()
    train_labels_dir = root / "data" / "yolo_dataset" / "labels" / "train"
    if train_labels_dir.exists():
        for label_file in train_labels_dir.glob("*.txt"):
            for line in label_file.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if parts:
                    cls_idx = int(parts[0])
                    if 0 <= cls_idx < len(CLASS_ORDER):
                        train_counts[CLASS_ORDER[cls_idx]] += 1

    total_train_boxes = sum(train_counts.values())
    categories = {}
    for cls_name in CLASS_ORDER:
        count = train_counts[cls_name]
        share = (count / total_train_boxes) if total_train_boxes > 0 else 0.0
        m = metrics_by_class[cls_name]
        categories[cls_name] = {
            **m,
            "train_count": count,
            "train_share": round(share, 4),
        }

    run_config = {}
    args_path = root / "runs" / "detect" / "waste_detector" / "args.yaml"
    if args_path.exists():
        with open(args_path, "r", encoding="utf-8") as f:
            raw_args = yaml.safe_load(f) or {}
        run_config = {
            "epochs": raw_args.get("epochs"),
            "imgsz": raw_args.get("imgsz"),
            "batch": raw_args.get("batch"),
            "model": raw_args.get("model"),
            "optimizer": raw_args.get("optimizer"),
            "device": raw_args.get("device"),
        }

    return {
        "classes": CLASS_ORDER,
        "categories": categories,
        "overall": overall_metrics,
        "total_train_annotations": total_train_boxes,
        "metrics_source": metrics_source,
        "training_config": run_config,
    }


def _extract_crop_features(image_bgr, xyxy):
    """Compute geometric and visual descriptors for a detected bounding box."""
    img_h, img_w = image_bgr.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in xyxy]
    x1 = max(0, min(x1, img_w - 1))
    y1 = max(0, min(y1, img_h - 1))
    x2 = max(x1 + 1, min(x2, img_w))
    y2 = max(y1 + 1, min(y2, img_h))

    box_w = x2 - x1
    box_h = y2 - y1
    area_pct = (box_w * box_h) / max(img_w * img_h, 1) * 100.0
    aspect_ratio = box_w / max(box_h, 1)

    crop = image_bgr[y1:y2, x1:x2]
    mean_bgr = crop.mean(axis=(0, 1)) if crop.size else np.zeros(3)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV) if crop.size else np.zeros((1, 1, 3))
    mean_hsv = hsv.mean(axis=(0, 1))

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.size else np.zeros((1, 1), dtype=np.uint8)
    edges = cv2.Canny(gray, 80, 180)
    edge_density = float((edges > 0).mean() * 100.0) if edges.size else 0.0

    return {
        "width_px": box_w,
        "height_px": box_h,
        "area_pct": round(float(area_pct), 2),
        "aspect_ratio": round(float(aspect_ratio), 2),
        "mean_rgb": [int(round(mean_bgr[2])), int(round(mean_bgr[1])), int(round(mean_bgr[0]))],
        "mean_hsv": [int(round(mean_hsv[0])), int(round(mean_hsv[1])), int(round(mean_hsv[2]))],
        "brightness": round(float(mean_hsv[2] / 255.0 * 100.0), 1),
        "saturation": round(float(mean_hsv[1] / 255.0 * 100.0), 1),
        "edge_density": round(edge_density, 1),
    }


def _draw_detections(image_bgr, detections):
    """Draw minimalist bounding boxes and numeric badges on an image copy."""
    canvas = image_bgr.copy()
    img_h, img_w = canvas.shape[:2]
    scale = max(min(img_w, img_h) / 720.0, 0.6)
    thickness = max(int(round(2.5 * scale)), 2)
    font_scale = max(0.55 * scale, 0.5)
    font_thickness = max(int(round(1.6 * scale)), 1)

    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det["bbox_xyxy"]]
        color = CLASS_COLORS_BGR.get(det["class_name"], (56, 189, 248))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

        label = f"#{det['id']} {det['class_name']} {det['confidence'] * 100:.0f}%"
        (tw, th), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness
        )
        pad_x, pad_y = 6, 4
        label_y1 = max(0, y1 - th - pad_y * 2 - baseline)
        label_y2 = label_y1 + th + pad_y * 2 + baseline
        label_x2 = min(img_w, x1 + tw + pad_x * 2)
        cv2.rectangle(canvas, (x1, label_y1), (label_x2, label_y2), color, -1)
        cv2.putText(
            canvas,
            label,
            (x1 + pad_x, label_y2 - pad_y - baseline),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            font_thickness,
            cv2.LINE_AA,
        )

    return canvas


def analyze_image_bgr(model, image_bgr, conf=0.25, iou=0.45, draw_boxes=True):
    """Run per-object waste detection and extract all-class probability vectors."""
    t0 = time.perf_counter()
    img_h, img_w = image_bgr.shape[:2]
    raw_preds = {}

    def _capture_raw_preds(_module, _inp, out):
        tensor = out[0] if isinstance(out, (tuple, list)) else out
        raw_preds["out"] = tensor.detach().clone()

    with _INFER_LOCK:
        hook_handle = model.model.model[-1].register_forward_hook(_capture_raw_preds)
        try:
            results = model.predict(source=image_bgr, conf=conf, iou=iou, verbose=False)
        finally:
            hook_handle.remove()

    result = results[0]
    boxes = result.boxes
    all_class_scores = None

    if "out" in raw_preds and len(boxes) > 0:
        nms_out = nms.non_max_suppression(
            raw_preds["out"].clone(),
            conf_thres=conf,
            iou_thres=iou,
            max_det=300,
            return_idxs=True,
        )
        kept_idxs = nms_out[1][0]
        if len(kept_idxs) == len(boxes):
            all_class_scores = raw_preds["out"][0, 4:, kept_idxs].T.cpu().numpy()

    detections = []
    counts_by_class = {cls_name: 0 for cls_name in CLASS_ORDER}
    max_scores_by_class = {cls_name: 0.0 for cls_name in CLASS_ORDER}

    for idx, box in enumerate(boxes):
        cls_id = int(box.cls[0])
        cls_name = model.names.get(cls_id, CLASS_ORDER[cls_id] if cls_id < len(CLASS_ORDER) else str(cls_id))
        confidence = float(box.conf[0])
        xyxy = [float(v) for v in box.xyxy[0].tolist()]
        xywhn = [float(v) for v in box.xywhn[0].tolist()]

        if all_class_scores is not None:
            raw_vec = [float(all_class_scores[idx][i]) for i in range(len(CLASS_ORDER))]
        else:
            raw_vec = [confidence if i == cls_id else 0.0 for i in range(len(CLASS_ORDER))]

        scores_dict = {
            CLASS_ORDER[i]: round(raw_vec[i], 4) for i in range(len(CLASS_ORDER))
        }
        score_sum = sum(raw_vec)
        normalized_dict = {
            CLASS_ORDER[i]: round((raw_vec[i] / score_sum) if score_sum > 0 else 0.0, 4)
            for i in range(len(CLASS_ORDER))
        }

        if cls_name in counts_by_class:
            counts_by_class[cls_name] += 1
        for k, v in scores_dict.items():
            if v > max_scores_by_class[k]:
                max_scores_by_class[k] = v

        detections.append(
            {
                "id": idx + 1,
                "class_id": cls_id,
                "class_name": cls_name,
                "confidence": round(confidence, 4),
                "scores": scores_dict,
                "normalized_distribution": normalized_dict,
                "bbox_xyxy": [round(v, 1) for v in xyxy],
                "bbox_norm": [round(v, 4) for v in xywhn],
                "features": _extract_crop_features(image_bgr, xyxy),
            }
        )

    annotated_bgr = _draw_detections(image_bgr, detections) if draw_boxes else None
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    return {
        "image_size": {"width": img_w, "height": img_h},
        "detections": detections,
        "summary": {
            "total_objects": len(detections),
            "counts_by_class": counts_by_class,
            "image_category_scores": {k: round(v, 4) for k, v in max_scores_by_class.items()},
        },
        "annotated_bgr": annotated_bgr,
        "inference_ms": elapsed_ms,
    }


def detect_waste(model, image_path, conf=0.35, iou=0.45, save=True):
    image_path = Path(image_path)

    if not image_path.exists():
        print(f"Error: Image not found at {image_path}")
        return None

    print(f"\nDetecting waste in: {image_path}")

    # Run detection
    results = model.predict(
        source=str(image_path),
        conf=conf,
        iou=iou,
        save=save,
        project="runs/detect",
        name="inference",
        exist_ok=True,
    )

    waste_summary = {"general": 0, "plastic": 0, "paper": 0, "metal": 0}
    total_objects = 0

    for result in results:
        boxes = result.boxes
        if len(boxes) > 0:
            for box in boxes:
                cls_id = int(box.cls[0])
                cls_name = model.names[cls_id]
                confidence = float(box.conf[0])

                waste_summary[cls_name] += 1
                total_objects += 1
                print(f"  {cls_name}: {confidence:.2f}")

    print("\nDetection Summary")
    print(f"Total objects: {total_objects}")

    for waste_type, count in waste_summary.items():
        if count > 0:
            percentage = (count / total_objects * 100) if total_objects > 0 else 0
            print(f"  {waste_type.capitalize()}: {count} ({percentage:.1f}%)")

    if save:
        print("\nAnnotated images saved to runs/detect/inference/")

    return {"total": total_objects, "categories": waste_summary, "results": results}


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Run YOLOv8 waste material detection")
    parser.add_argument(
        "image_path",
        nargs="?",
        default=None,
        help="Path to image or directory of images",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Path to trained weights (.pt)",
    )
    parser.add_argument("--conf", type=float, default=0.35, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="IoU threshold")
    parser.add_argument("--no-save", action="store_true", help="Do not save annotated images")
    args = parser.parse_args()

    model = load_model(args.model)
    if model is None:
        return

    if args.image_path:
        image_path = args.image_path
    else:
        default_test = Path("data/yolo_dataset/images/test")
        image_path = str(default_test if default_test.exists() else Path("TACO/data/batch_1"))
        print(f"No image specified, using: {image_path}")
        print("Usage: python waste_detector.py <image_path>")

    summary = detect_waste(
        model,
        image_path,
        conf=args.conf,
        iou=args.iou,
        save=not args.no_save,
    )

    if summary:
        print("\nEnd")


if __name__ == "__main__":
    main()
