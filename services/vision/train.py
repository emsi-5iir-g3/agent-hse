import os
import sys
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]   # racine du projet agent-hse
os.environ.setdefault("MLFLOW_TRACKING_URI", f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
os.environ.setdefault("MLFLOW_EXPERIMENT_NAME", "ppe-detection")

if __name__ == "__main__":
    # Usage : python services/vision/train.py yolov8s 100
    model_name = sys.argv[1] if len(sys.argv) > 1 else "yolov8n"
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 50

    model = YOLO(f"{model_name}.pt")
    model.train(
        data="construction-ppe.yaml",
        epochs=epochs,
        imgsz=640,
        batch=8,
        workers=2,
        device=0,
        project=str(ROOT / "runs" / "ppe"),   # chemin absolu : plus de runs/detect/ ajouté
        name=f"{model_name}_e{epochs}",
        exist_ok=True,
        patience=20,
    )

    best_path = model.trainer.best             # chemin réel de best.pt
    print("Meilleur modèle :", best_path)

    best = YOLO(best_path)
    metrics = best.val(data="construction-ppe.yaml", split="val", device=0)
    print("mAP50    :", round(metrics.box.map50, 3))
    print("mAP50-95 :", round(metrics.box.map, 3))
