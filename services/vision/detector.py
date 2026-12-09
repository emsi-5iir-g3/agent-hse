"""Service vision — briques 2a et 2b : détection, suivi, seuils par classe,
confirmation temporelle et événements JSON.

Usage :
    python services/vision/detector.py <video> [--config configs/vision.yaml] [--save] [--show]

    Les événements confirmés sont écrits dans runs/vision/<nom>_events.jsonl (une ligne JSON
    par événement) et affichés dans la console.
    --save : écrit la vidéo annotée dans runs/vision/<nom>_annotated.mp4 (ignoré par Git)
    --show : affiche la vidéo annotée dans une fenêtre (touche q pour quitter)

Brique 2c : chaque événement reçoit une capture aux têtes pixelisées
(runs/vision/snapshots/<event_id>.jpg) ; la vidéo annotée est elle aussi floutée.

Brique 2d : intrusions en zone interdite (configs/zones.json) et proximité
piéton-chariot (rules.py), confirmées comme les violations d'EPI.

Brique 2e : chaque violation d'EPI est rattachée à la personne suivie qui la
contient (`attach_to_person`) : une alerte par personne et par type de violation.
"""
import argparse
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]   # racine du projet agent-hse
PPE_VIOLATIONS = {"no_helmet", "no_vest", "no_gloves", "no_boots", "no_goggle"}
RULE_VIOLATIONS = {"zone_intrusion", "forklift_proximity"}   # produites par rules.py
VIOLATIONS = PPE_VIOLATIONS | RULE_VIOLATIONS


@dataclass
class Detection:
    """Une détection sur une image, après suivi (ou une violation produite par une règle)."""
    track_id: int | None       # identifiant ByteTrack (None si l'objet n'est pas encore suivi)
    cls: str                   # nom de la classe (ex. "no_helmet")
    conf: float                # score de confiance
    xyxy: tuple[float, float, float, float]   # boîte en pixels (x1, y1, x2, y2)
    meta: dict | None = None   # informations propres aux règles (nom de zone, distance...)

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


# Équipements uniques : une personne ne peut pas à la fois porter et ne pas porter.
# (gants et chaussures exclus : un gant mis et l'autre non est un cas réel.)
WORN_BY_ONE = {"no_helmet": "helmet", "no_vest": "vest", "no_goggle": "goggles"}


def resolve_conflicts(dets: list[Detection], iou_thr: float = 0.5) -> list[Detection]:
    """Résout les détections contradictoires sur un même objet (brique 2e).

    Le modèle détecte parfois au même endroit `helmet` ET `no_helmet` (cas réel :
    conducteur de 13762706, couvre-chef ambigu, helmet 0,45 / no_helmet 0,33).
    Pour chaque paire violation / équipement unique (WORN_BY_ONE) avec IoU >= `iou_thr`,
    on garde la détection la plus confiante et on écarte l'autre.
    """
    from events import iou
    dropped = set()
    for i, v in enumerate(dets):
        positive = WORN_BY_ONE.get(v.cls)
        if positive is None:
            continue
        for j, p in enumerate(dets):
            if p.cls == positive and iou(v.xyxy, p.xyxy) >= iou_thr:
                dropped.add(i if p.conf >= v.conf else j)
    return [d for k, d in enumerate(dets) if k not in dropped]


def containment(inner, outer) -> float:
    """Part de la boîte `inner` contenue dans la boîte `outer` (0 à 1)."""
    x1, y1, x2, y2 = inner
    ox1, oy1, ox2, oy2 = outer
    inter = max(0.0, min(x2, ox2) - max(x1, ox1)) * max(0.0, min(y2, oy2) - max(y1, oy1))
    return inter / max((x2 - x1) * (y2 - y1), 1e-6)


def attach_to_person(dets: list[Detection], min_containment: float = 0.5) -> list[Detection]:
    """Rattache chaque violation d'EPI à la personne suivie qui la contient (brique 2e).

    Les petites boîtes de violation (no_helmet...) changent souvent d'identifiant
    ByteTrack ; le suivi des boîtes `Person` est bien plus stable. La violation prend
    donc l'identifiant et la boîte de la personne qui contient au moins
    `min_containment` de sa surface (la plus petite en cas d'égalité, pour ne pas
    choisir une personne au premier plan qui la masque).

    Sans personne, la violation est rattachée au chariot (`forklift`) qui la contient :
    c'est son conducteur, souvent mal détecté comme `Person`, alors que le chariot est
    suivi de façon très stable (cas réel : vidéo 13762706, conducteur en mouvement).
    Sans personne ni chariot : inchangée.
    """
    # porteurs par ordre de priorité : la personne, puis le chariot (conducteur)
    carriers = [[c for c in dets if c.cls == cls and c.track_id is not None]
                for cls in ("Person", "forklift")]
    out = []
    for d in dets:
        best = None
        if d.cls in PPE_VIOLATIONS:
            for group in carriers:
                best = _best_carrier(d, group, dets, min_containment)
                if best is not None:
                    break
        if best is None:
            out.append(d)
        else:
            out.append(Detection(track_id=best.track_id, cls=d.cls, conf=d.conf, xyxy=best.xyxy,
                                 meta={**(d.meta or {}), "porteur": best.cls,
                                       "violation_bbox": [round(v, 1) for v in d.xyxy]}))
    return out


def _best_carrier(d: Detection, carriers: list[Detection], dets: list[Detection],
                  min_containment: float) -> Detection | None:
    """Porteur (personne ou chariot) qui contient le mieux la violation `d`, ou None."""
    positive = WORN_BY_ONE.get(d.cls)                  # ex. no_vest -> vest
    best, best_key = None, None
    for c in carriers:
        ratio = containment(d.xyxy, c.xyxy)
        if ratio < min_containment:
            continue
        # cohérence : pas de no_vest rattaché à un porteur dans lequel un gilet est détecté
        # (cas réel : la boîte d'une personne non détectée tombait dans celle d'un voisin)
        if positive and any(o.cls == positive and containment(o.xyxy, c.xyxy) >= min_containment
                            for o in dets):
            continue
        cx1, cy1, cx2, cy2 = c.xyxy
        key = (ratio, -(cx2 - cx1) * (cy2 - cy1))        # plus contenue, puis plus petite
        if best_key is None or key > best_key:
            best, best_key = c, key
    return best


def tracker_config(cfg: dict, fps: float, out_dir: Path) -> str:
    """Fichier de config ByteTrack dont la mémoire (`track_buffer`, en images) correspond
    à `tracker_buffer_s` secondes pour cette vidéo. Sans ce réglage : tracker d'origine."""
    tracker = cfg.get("tracker", "bytetrack.yaml")
    if "tracker_buffer_s" not in cfg:
        return tracker
    from ultralytics.utils import YAML
    from ultralytics.utils.checks import check_yaml
    params = YAML.load(check_yaml(tracker))
    params["track_buffer"] = max(1, round(cfg["tracker_buffer_s"] * fps))
    path = out_dir / f"bytetrack_{params['track_buffer']}img.yaml"
    path.write_text(yaml.safe_dump(params), encoding="utf-8")
    return str(path)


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
    import numpy as np

    from events import ViolationConfirmer
    from privacy import anonymize, save_snapshot
    from rules import forklift_proximity, load_zones, zone_intrusions

    zones = load_zones(ROOT / cfg.get("zones_file", "configs/zones.json"),
                       cfg.get("camera_id", "cam-01"))
    prox_cfg = cfg.get("proximity", {})

    model = load_model(cfg["model_uri"])
    class_conf, default_conf = cfg.get("class_conf", {}), cfg.get("default_conf", 0.25)
    confirmer = ViolationConfirmer(**cfg.get("confirmation", {}), severity=cfg.get("severity"),
                                   camera_id=cfg.get("camera_id", "cam-01"))
    fps = cv2.VideoCapture(str(video)).get(cv2.CAP_PROP_FPS) or 25

    writer = None
    out_dir = ROOT / "runs" / "vision"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{Path(video).stem}_annotated.mp4"
    events_path = out_dir / f"{Path(video).stem}_events.jsonl"
    events_file = open(events_path, "w", encoding="utf-8")
    n_frames, per_class, violation_tracks, n_events = 0, Counter(), set(), Counter()
    person_tracks: set[int] = set()
    assoc_cfg = cfg.get("association", {})
    t0 = time.perf_counter()

    # stream=True : un générateur, la vidéo n'est jamais chargée entièrement en mémoire
    for result in model.track(source=str(video), stream=True, persist=True,
                              tracker=tracker_config(cfg, fps, out_dir),
                              conf=min_conf(cfg), imgsz=cfg.get("imgsz", 640),
                              device=cfg.get("device", 0), verbose=False):
        raw = to_detections(result)                 # toutes les détections (>= seuil minimal)
        dets = resolve_conflicts(filter_detections(raw, class_conf, default_conf))
        # règles spatiales : violations virtuelles, confirmées comme les EPI
        shape = result.orig_img.shape
        rule_hits = zone_intrusions(dets, zones, shape) + forklift_proximity(dets, shape, **prox_cfg)
        # violations d'EPI rattachées à la personne suivie (identifiant stable)
        attached = attach_to_person(dets, assoc_cfg.get("min_containment", 0.5))
        # instant de l'image dans la vidéo (en direct, on utiliserait l'horloge)
        for ev in confirmer.update(n_frames / fps, attached + rule_hits):
            # vie privée : on floute à partir de TOUTES les détections (mieux vaut trop flouter)
            ev.snapshot = save_snapshot(result.orig_img, raw, ev, out_dir / "snapshots")
            events_file.write(ev.to_json() + "\n")
            n_events[ev.cls] += 1
            print(f"[ALERTE] t={ev.video_time_s:>6.2f}s  {ev.cls:<10} gravité={ev.severity:<8} "
                  f"id={ev.track_id}  conf={ev.conf}")
        n_frames += 1
        per_class.update(d.cls for d in dets + rule_hits)
        # identifiants bruts des violations (avant rattachement), pour mesurer le gain de la 2e
        violation_tracks.update((d.cls, d.track_id) for d in dets + rule_hits
                                if d.is_violation and d.track_id is not None)
        person_tracks.update(d.track_id for d in dets if d.cls == "Person" and d.track_id is not None)

        if save or show:
            frame = draw(anonymize(result.orig_img, raw), dets + rule_hits)   # vidéo annotée floutée
            for z in zones:                                 # zones interdites en orange
                pts = [(int(x * shape[1]), int(y * shape[0])) for x, y in z.polygon.exterior.coords]
                cv2.polylines(frame, [np.array(pts, dtype=np.int32)], True, (0, 140, 255),
                              max(2, shape[1] // 640))
            if save:
                if writer is None:
                    h, w = frame.shape[:2]
                    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                writer.write(frame)
            if show:
                cv2.imshow("agent-hse vision", cv2.resize(frame, (1280, 720)))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    elapsed = time.perf_counter() - t0
    events_file.close()
    if writer is not None:
        writer.release()
    if show:
        cv2.destroyAllWindows()

    return {
        "frames": n_frames,
        "fps": n_frames / elapsed if elapsed else 0.0,
        "detections_par_classe": dict(per_class.most_common()),
        "violations_suivies": dict(Counter(cls for cls, _ in violation_tracks)),
        "personnes_suivies": len(person_tracks),
        "evenements": dict(n_events),
        "fichier_evenements": str(events_path),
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
