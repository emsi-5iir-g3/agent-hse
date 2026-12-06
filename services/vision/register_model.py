"""Enregistre un détecteur d'EPI dans le Model Registry MLflow.

Usage :
    python services/vision/register_model.py <chemin/best.pt> <nom_du_run> [alias]

Étapes :
  1. valide le modèle sur Construction-PPE (split val) et calcule les métriques
     par classe, en particulier précision/rappel de no_helmet et no_vest ;
  2. crée un run MLflow « register_<nom_du_run> » dans l'expérience ppe-detection ;
  3. journalise le modèle comme modèle pyfunc (les poids best.pt sont un artefact)
     et l'enregistre sous le nom « ppe-detector » ;
  4. pose l'alias (par défaut « production ») sur la nouvelle version.

Le service vision charge ensuite le modèle avec :
    mlflow.pyfunc.load_model("models:/ppe-detector@production").unwrap_python_model().model
"""
import os
import sys
from pathlib import Path

import mlflow
import mlflow.pyfunc
from mlflow import MlflowClient
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]   # racine du projet agent-hse
TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
EXPERIMENT = os.environ.get("MLFLOW_EXPERIMENT_NAME", "ppe-detection")
MODEL_NAME = "ppe-detector"
VIOLATIONS = ("no_helmet", "no_vest")       # classes suivies par la métrique principale


class PPEDetector(mlflow.pyfunc.PythonModel):
    """Enveloppe pyfunc autour d'un modèle YOLO Ultralytics."""

    def load_context(self, context):
        from ultralytics import YOLO
        self.model = YOLO(context.artifacts["weights"])

    def predict(self, context, model_input, params=None):
        # model_input : liste de chemins d'images ou de tableaux numpy (BGR)
        conf = (params or {}).get("conf", 0.25)
        results = self.model.predict(list(model_input), conf=conf, verbose=False)
        return [
            {
                "classes": [res.names[int(c)] for c in res.boxes.cls],
                "conf": res.boxes.conf.tolist(),
                "xyxy": res.boxes.xyxy.tolist(),
            }
            for res in results
        ]


def evaluate(weights: str) -> dict:
    """Valide le modèle et renvoie les métriques globales + par classe."""
    res = YOLO(weights).val(data="construction-ppe.yaml", split="val", batch=8,
                            workers=2, device=0, plots=False, verbose=False)
    metrics = {
        "val_mAP50": res.box.map50,
        "val_mAP50-95": res.box.map,
        "val_precision": res.box.mp,
        "val_recall": res.box.mr,
        "inference_ms": res.speed["inference"],
    }
    for i, c in enumerate(res.box.ap_class_index):
        p, r, ap50, ap = res.box.class_result(i)
        name = res.names[int(c)]
        metrics[f"{name}_P"] = p
        metrics[f"{name}_R"] = r
        metrics[f"{name}_AP50"] = ap50
    return metrics


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    weights = Path(sys.argv[1]).resolve()
    run_name = sys.argv[2]
    alias = sys.argv[3] if len(sys.argv) > 3 else "production"
    if not weights.exists():
        sys.exit(f"Poids introuvables : {weights}")

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)

    metrics = evaluate(str(weights))
    for v in VIOLATIONS:
        print(f"{v:<10} P={metrics[f'{v}_P']:.3f}  R={metrics[f'{v}_R']:.3f}")

    with mlflow.start_run(run_name=f"register_{run_name}") as run:
        mlflow.log_params({"source_run": run_name, "weights": weights.name})
        mlflow.log_metrics(metrics)
        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=PPEDetector(),
            artifacts={"weights": str(weights)},
            registered_model_name=MODEL_NAME,
        )

    client = MlflowClient()
    version = info.registered_model_version
    client.set_registered_model_alias(MODEL_NAME, alias, version)
    client.update_model_version(
        MODEL_NAME, version,
        description=(f"{run_name} — no_helmet R={metrics['no_helmet_R']:.3f}, "
                     f"no_vest R={metrics['no_vest_R']:.3f}, mAP50={metrics['val_mAP50']:.3f}"),
    )
    client.set_model_version_tag(MODEL_NAME, version, "source_run", run_name)
    print(f"Enregistré : models:/{MODEL_NAME}@{alias} (version {version}, run {run.info.run_id})")
