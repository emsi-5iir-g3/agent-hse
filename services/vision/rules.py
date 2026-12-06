"""Service vision — brique 2d : zones interdites et proximité piéton-chariot.

Ces règles transforment les détections d'une image en « violations virtuelles »
(objets `Detection` de classe `zone_intrusion` ou `forklift_proximity`), qui
passent ensuite par la MÊME confirmation temporelle que les EPI (events.py).

Principes :
  - la position d'une personne au sol = ses pieds (milieu du bas de sa boîte) ;
  - si les pieds sont hors champ (boîte coupée par le bas de l'image), la position
    au sol est inconnue : aucune règle n'est appliquée (pas de fausse alerte) ;
  - zones : polygones en coordonnées RELATIVES (0..1) dans configs/zones.json,
    indépendants de la résolution de la caméra ;
  - proximité : distance pieds -> base du chariot, divisée par la hauteur de la
    personne (compense en partie la perspective) ; le conducteur (boîte presque
    entièrement dans celle du chariot) est ignoré.
Limite : distance mesurée dans l'image (2D), pas au sol en mètres ; une calibration
de la caméra (homographie) permettrait de passer en mètres.
"""
import json
from dataclasses import dataclass
from pathlib import Path

from shapely.geometry import Point, Polygon, box

from detector import Detection


@dataclass
class Zone:
    name: str
    polygon: Polygon            # coordonnées relatives (0..1)
    severity: str = "haute"


def load_zones(path: str | Path, camera_id: str) -> list[Zone]:
    """Lit les zones d'une caméra ; renvoie [] si le fichier ou la caméra n'existe pas."""
    path = Path(path)
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return [Zone(z["name"], Polygon(z["polygon"]), z.get("severity", "haute"))
            for z in data.get(camera_id, [])]


def feet(d: Detection, frame_h: int, bottom_margin: float = 0.02):
    """Point des pieds (x, y) en pixels, ou None si le bas de la personne est hors champ."""
    x1, _, x2, y2 = d.xyxy
    if y2 >= frame_h * (1 - bottom_margin):
        return None
    return ((x1 + x2) / 2, y2)


def zone_intrusions(dets, zones: list[Zone], frame_shape) -> list[Detection]:
    """Une violation `zone_intrusion` par personne dont les pieds sont dans une zone."""
    h, w = frame_shape[:2]
    hits = []
    for d in dets:
        if d.cls != "Person" or (p := feet(d, h)) is None:
            continue
        rel = Point(p[0] / w, p[1] / h)
        for z in zones:
            if z.polygon.contains(rel):
                hits.append(Detection(track_id=d.track_id, cls="zone_intrusion", conf=d.conf,
                                      xyxy=d.xyxy, meta={"zone": z.name, "severity": z.severity}))
                break                                    # une seule zone par personne et par image
    return hits


def forklift_proximity(dets, frame_shape, max_dist: float = 0.5,
                       driver_overlap: float = 0.6, base_ratio: float = 0.25) -> list[Detection]:
    """Une violation `forklift_proximity` par piéton trop proche d'un chariot.

    max_dist       : distance maximale, en hauteurs de personne
    driver_overlap : part de la boîte de la personne dans celle du chariot au-delà de
                     laquelle on la considère comme le conducteur
    base_ratio     : hauteur de la base du chariot (contact au sol), en part de sa boîte
    """
    h = frame_shape[0]
    forklifts = [d for d in dets if d.cls == "forklift"]
    hits = []
    for d in dets:
        if d.cls != "Person" or (p := feet(d, h)) is None:
            continue
        person = box(*d.xyxy)
        person_h = d.xyxy[3] - d.xyxy[1]
        best = None
        for f in forklifts:
            fbox = box(*f.xyxy)
            if person.area and person.intersection(fbox).area / person.area >= driver_overlap:
                best = None                              # c'est le conducteur
                break
            fx1, fy1, fx2, fy2 = f.xyxy
            base = box(fx1, fy2 - base_ratio * (fy2 - fy1), fx2, fy2)
            dist = Point(p).distance(base) / max(person_h, 1)
            if dist <= max_dist and (best is None or dist < best):
                best = dist
        if best is not None:
            hits.append(Detection(track_id=d.track_id, cls="forklift_proximity", conf=d.conf,
                                  xyxy=d.xyxy, meta={"distance_hauteurs_personne": round(best, 2)}))
    return hits
