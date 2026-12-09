"""Service vision — brique 2b : confirmation temporelle et événements JSON.

Principe :
  - une violation (ex. no_helmet) est suivie par son identifiant ByteTrack ;
  - elle est CONFIRMÉE quand elle est détectée sur au moins `min_ratio` des images
    de la dernière fenêtre de `window_s` secondes, et depuis au moins
    `min_ratio * window_s` secondes (filtre les détections isolées) ;
  - un seul événement par objet suivi ;
  - déduplication : si ByteTrack change d'identifiant pour la même personne, la
    nouvelle boîte est au même endroit (IoU >= `dedup_iou`, ou centre de l'une dans
    l'autre) qu'une alerte de même classe vue il y a moins de `cooldown_s` secondes
    -> pas de nouvel événement ; le nouvel ID hérite de l'alerte, dont la position
    est mise à jour à chaque image (l'alerte suit la personne qui se déplace).
"""
import json
import uuid
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

# Gravité par défaut ; surchargeable par la config (clé `severity`)
DEFAULT_SEVERITY = {
    "no_helmet": "haute",
    "no_vest": "moyenne",
    "no_goggle": "moyenne",
    "no_gloves": "faible",
    "no_boots": "faible",
    "forklift_proximity": "haute",
    "zone_intrusion": "haute",      # remplacée par la gravité de la zone si elle est définie
}

# Type d'événement selon la classe (les classes EPI donnent "ppe_violation")
EVENT_TYPES = {"zone_intrusion": "zone_intrusion", "forklift_proximity": "forklift_proximity"}


def iou(a, b) -> float:
    """Intersection sur union de deux boîtes (x1, y1, x2, y2)."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def center_in(a, b) -> bool:
    """Vrai si le centre de la boîte `a` est dans la boîte `b`."""
    cx, cy = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
    return b[0] <= cx <= b[2] and b[1] <= cy <= b[3]


@dataclass
class Event:
    """Événement de sécurité confirmé, sérialisable en JSON."""
    type: str                  # "ppe_violation", "zone_intrusion" ou "forklift_proximity"
    cls: str                   # classe de violation
    severity: str              # haute / moyenne / faible
    track_id: int
    camera_id: str
    video_time_s: float        # position dans la vidéo
    timestamp: str             # horodatage UTC ISO 8601
    conf: float                # confiance moyenne sur la fenêtre
    bbox: list[float]          # dernière boîte (x1, y1, x2, y2) en pixels
    snapshot: str | None = None   # capture floutée (brique 2c)
    details: dict | None = None   # infos de la règle : nom de zone, distance... (brique 2d)
    event_id: str = field(default_factory=lambda: uuid.uuid4().hex)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)


class ViolationConfirmer:
    """Transforme des détections image par image en événements confirmés."""

    def __init__(self, window_s: float = 1.0, min_ratio: float = 0.6,
                 cooldown_s: float = 30.0, dedup_iou: float = 0.3,
                 severity: dict[str, str] | None = None, camera_id: str = "cam-01"):
        self.window_s, self.min_ratio = window_s, min_ratio
        self.cooldown_s, self.dedup_iou = cooldown_s, dedup_iou
        self.severity = {**DEFAULT_SEVERITY, **(severity or {})}
        self.camera_id = camera_id
        self.frame_times: deque[float] = deque()          # instants des images de la fenêtre
        self.hits: dict[tuple, deque] = {}                 # (cls, id) -> deque[(t, conf, box)]
        self.alerted: dict[tuple, tuple] = {}              # (cls, id) -> (dernière boîte, dernier instant)

    def _same_place(self, a, b) -> bool:
        """Même personne probable : boîtes qui se recouvrent, ou centre de l'une dans l'autre
        (cas d'une petite boîte de tête comparée à la grande boîte de la personne)."""
        return iou(a, b) >= self.dedup_iou or center_in(a, b) or center_in(b, a)

    def _find_alerted(self, cls: str, box, t: float):
        """Clé d'une alerte récente de même classe au même endroit, ou None."""
        for (c, k), (last, seen) in self.alerted.items():
            if c == cls and t - seen <= self.cooldown_s and self._same_place(box, last):
                return (c, k)
        return None

    def _is_duplicate(self, cls: str, box, t: float) -> bool:
        """Vrai si la boîte correspond à une alerte récente de même classe (changement d'ID)."""
        return self._find_alerted(cls, box, t) is not None

    def update(self, t: float, dets) -> list[Event]:
        """Traite les détections de l'image à l'instant `t` (secondes) ; renvoie les nouveaux événements."""
        # 1. Fenêtre glissante des images
        self.frame_times.append(t)
        while self.frame_times and self.frame_times[0] < t - self.window_s:
            self.frame_times.popleft()

        # 2. Enregistrement des violations suivies
        for d in dets:
            if not d.is_violation or d.track_id is None:
                continue
            key = (d.cls, d.track_id)
            if key in self.alerted:                        # objet déjà alerté : on suit sa position
                self.alerted[key] = (d.xyxy, t)
                continue
            # nouvel ID au même endroit qu'une alerte en cours : même personne (changement
            # d'ID). Il hérite de l'alerte, qui suit ainsi la personne quand elle se déplace.
            if (match := self._find_alerted(d.cls, d.xyxy, t)) is not None:
                self.alerted[key] = self.alerted[match] = (d.xyxy, t)
                self.hits.pop(key, None)
                continue
            self.hits.setdefault(key, deque()).append((t, d.conf, d.xyxy, d.meta))

        # 3. Confirmation
        events = []
        for key in list(self.hits):
            q = self.hits[key]
            while q and q[0][0] < t - self.window_s:
                q.popleft()
            if not q:
                del self.hits[key]
                continue
            # présente sur assez d'images de la fenêtre ET depuis assez longtemps
            # (sans la durée minimale, une seule image en début de vidéo suffirait)
            if (len(q) < self.min_ratio * len(self.frame_times)
                    or q[-1][0] - q[0][0] < self.min_ratio * self.window_s):
                continue
            cls, tid = key
            box, meta = q[-1][2], q[-1][3]
            duplicate = self._is_duplicate(cls, box, t)
            self.alerted[key] = (box, t)                   # confirmé : plus jamais réalerté
            del self.hits[key]
            if duplicate:
                continue
            details = {k: v for k, v in (meta or {}).items() if k != "severity"} or None
            events.append(Event(
                type=EVENT_TYPES.get(cls, "ppe_violation"), cls=cls,
                severity=(meta or {}).get("severity") or self.severity.get(cls, "faible"),
                track_id=tid, camera_id=self.camera_id, video_time_s=round(t, 2),
                timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                conf=round(sum(h[1] for h in q) / len(q), 3),
                bbox=[round(v, 1) for v in box],
                details=details,
            ))

        # 4. Oubli des alertes trop anciennes
        self.alerted = {k: v for k, v in self.alerted.items() if t - v[1] <= self.cooldown_s}
        return events
