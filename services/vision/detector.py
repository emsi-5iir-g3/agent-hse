"""Service vision — brique 2a : détection + suivi + seuils par classe.

Usage :
    python services/vision/detector.py <video> [--config configs/vision.yaml] [--save] [--show]

    --save : écrit la vidéo annotée dans runs/vision/<nom>_annotated.mp4 (ignoré par Git)
    --show : affiche la vidéo annotée dans une fenêtre (touche q pour quitter)

Les briques suivantes (confirmation temporelle, zones interdites, proximité,
floutage, événements JSON) s'appuieront sur `Detection` et `filter_detections`.
"""
import argparse
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]   # racine du projet agent-hse
VIOLATIONS = {"no_helmet", "no_vest", "no_gloves", "no_boots", "no_goggle"}


@dataclass
class Detection:
    """Une détection sur une image, après suivi."""
    track_id: int | None       # identifiant ByteTrack (None si l'objet n'est pas encore suivi)
    cls: str                   # nom de la classe (ex. "no_helmet")
    conf: float                # score de confiance
    xyxy: tuple[float, float, float, float]   # boîte en pixels (x1, y1, x2, y2)

    @property
    def is_violation(self) -> bool:
        return self.cls in VIOLATIONS


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def min_conf(cfg: dict) -> float:
    """Seuil le plus bas de la config : c'est celui passé au modèle, le tri fin se fait ensuite."""
    return min([cfg.get("default_conf", 0.25), *cfg.get("class_conf", {}).values()])


def filter_detections(dets: list[Detection], class_conf: dict[str, float],
                      default_conf: float) -> list[Detection]:
    """Garde une détection si sa confiance atteint le seuil de sa classe."""
    return [d for d in dets if d.conf >= class_conf.get(d.cls, default_conf)]


def load_model(model_uri: str):
    """Charge le modèle YOLO depuis le Model Registry MLflow ou depuis un fichier .pt."""
    if model_uri.startswith("models:/"):
        import os
        import mlflow
        os.environ.setdefault("MLFLOW_TRACKING_URI", f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
        return mlflow.pyfunc.load_model(model_uri).unwrap_python_model().model
    from ultralytics import YOLO
    return YOLO(model_uri)


def to_detections(result) -> list[Detection]:
    """Convertit un résultat Ultralytics en liste de `Detection`."""
    boxes = result.boxes
    ids = boxes.id.int().tolist() if boxes.id is not None else [None] * len(boxes)
    return [
        Detection(track_id=tid, cls=result.names[int(c)], conf=float(s),
                  xyxy=tuple(float(v) for v in xyxy))
        for tid, c, s, xyxy in zip(ids, boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist())
    ]


def draw(frame, dets: list[Detection]):
    """Dessine les boîtes : rouge pour les violations, vert pour le reste."""
    import cv2
    for d in dets:
        x1, y1, x2, y2 = map(int, d.xyxy)
        color = (0, 0, 255) if d.is_violation else (0, 200, 0)
        thick = max(2, frame.shape[1] // 640)              # trait lisible même en 4K
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)
        label = f"{d.cls} #{d.track_id} {d.conf:.2f}" if d.track_id is not None else f"{d.cls} {d.conf:.2f}"
        cv2.putText(frame, label, (x1, max(0, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5 * thick / 2, color, thick)
    return frame


def run(video: str | Path, cfg: dict, save: bool = False, show: bool = False) -> dict:
    """Traite une vidéo image par image et renvoie des statistiques simples."""
    import cv2

    model = load_model(cfg["model_uri"])
    class_conf, default_conf = cfg.get("class_conf", {}), cfg.get("default_conf", 0.25)

    writer = None
    out_path = ROOT / "runs" / "vision" / f"{Path(video).stem}_annotated.mp4"
    n_frames, per_class, violation_tracks = 0, Counter(), set()
    t0 = time.perf_counter()

    # stream=True : un générateur, la vidéo n'est jamais chargée entièrement en mémoire
    for result in model.track(source=str(video), stream=True, persist=True,
                              tracker=cfg.get("tracker", "bytetrack.yaml"),
                              conf=min_conf(cfg), imgsz=cfg.get("imgsz", 640),
                              device=cfg.get("device", 0), verbose=False):
        dets = filter_detections(to_detections(result), class_conf, default_conf)
        n_frames += 1
        per_class.update(d.cls for d in dets)
        violation_tracks.update((d.cls, d.track_id) for d in dets
                                if d.is_violation and d.track_id is not None)

        if save or show:
            frame = draw(result.orig_img.copy(), dets)
            if save:
                if writer is None:
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    h, w = frame.shape[:2]
                    fps = cv2.VideoCapture(str(video)).get(cv2.CAP_PROP_FPS) or 25
                    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                writer.write(frame)
            if show:
                cv2.imshow("agent-hse vision", cv2.resize(frame, (1280, 720)))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    elapsed = time.perf_counter() - t0
    if writer is not None:
        writer.release()
    if show:
        cv2.destroyAllWindows()

    return {
        "frames": n_frames,
        "fps": n_frames / elapsed if elapsed else 0.0,
        "detections_par_classe": dict(per_class.most_common()),
        "violations_suivies": dict(Counter(cls for cls, _ in violation_tracks)),
        "sortie": str(out_path) if save else None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Détection + suivi des EPI sur une vidéo")
    parser.add_argument("video")
    parser.add_argument("--config", default=str(ROOT / "configs" / "vision.yaml"))
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    if not Path(args.video).exists():
        sys.exit(f"Vidéo introuvable : {args.video}")
    stats = run(args.video, load_config(args.config), save=args.save, show=args.show)
    for k, v in stats.items():
        print(f"{k:<22}: {v}")
