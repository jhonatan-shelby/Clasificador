"""Quick test to identify training crash cause"""

from pathlib import Path

from ultralytics import YOLO

print("Starting minimal training test...")

project_root = Path(__file__).resolve().parent.parent
data_yaml = project_root / "data" / "yolo_dataset" / "waste.yaml"

if not data_yaml.exists():
    print(f"Error: {data_yaml} not found")
    exit(1)

models_dir = project_root / "models"
models_dir.mkdir(exist_ok=True)

print("Loading model...")
model = YOLO(str(models_dir / "yolov8n.pt"))

print("Starting training with minimal config...")
print("This will run just 1 epoch to test for crashes")

try:
    results = model.train(
        data=str(data_yaml),
        epochs=1,
        imgsz=640,
        batch=1,  # Start with batch=1 to isolate the issue
        device="cpu",
        project="runs/detect",
        name="test_run",
        exist_ok=True,
        verbose=True,
        workers=0,  # Disable multiprocessing
    )
    print("\nSUCCESS: Training completed first epoch without crashing!")
    print("The issue may be batch size or workers related.")

except Exception as e:
    print(f"\nCRASH DETECTED: {type(e).__name__}")
    print(f"Error message: {e}")
    import traceback

    traceback.print_exc()
