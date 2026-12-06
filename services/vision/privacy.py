"""Service vision — brique 2c : respect de la vie privée.

Le détecteur d'EPI ne détecte pas les visages. On floute donc les zones où se
trouve forcément une tête :
  - le haut de chaque boîte `Person` (fraction `head_ratio` de la hauteur) ;
  - les boîtes liées à la tête, agrandies de `margin` ; pour un casque, la zone
    descend de `face_below` hauteur de casque, car le visage est en dessous.
  (Constat sur un plan rapproché : avec 35 % et sans `face_below`, le menton et la
  bouche restaient visibles.)
Le floutage est une PIXELISATION forte (quelques blocs par tête) : contrairement
à un flou gaussien léger, elle ne laisse pas de détails exploitables.

Seules les captures floutées sont écrites sur disque ; la vidéo brute n'est jamais stockée.
"""
from pathlib import Path

import cv2
import numpy as np

HEAD_CLASSES = {"helmet", "no_helmet", "goggles", "no_goggle"}


def head_regions(dets, frame_shape, head_ratio: float = 0.40, margin: float = 0.25,
                 face_below: float = 1.2):
    """Renvoie les rectangles (x1, y1, x2, y2) entiers à flouter, bornés à l'image."""
    h, w = frame_shape[:2]
    regions = []
    for d in dets:
        x1, y1, x2, y2 = d.xyxy
        bw, bh = x2 - x1, y2 - y1
        if d.cls == "Person":
            # tiers supérieur de la personne, légèrement élargi
            r = (x1 - 0.1 * bw, y1 - 0.05 * bh, x2 + 0.1 * bw, y1 + head_ratio * bh)
        elif d.cls in ("helmet", "no_helmet"):
            # le visage est SOUS le casque : on descend de 1,2 hauteur de casque (jusqu'au menton)
            r = (x1 - margin * bw, y1 - margin * bh, x2 + margin * bw, y2 + face_below * bh)
        elif d.cls in HEAD_CLASSES:
            # lunettes : boîte agrandie autour des yeux
            r = (x1 - margin * bw, y1 - margin * bh, x2 + margin * bw, y2 + 2 * margin * bh)
        else:
            continue
        rx1, ry1 = max(0, int(r[0])), max(0, int(r[1]))
        rx2, ry2 = min(w, int(r[2])), min(h, int(r[3]))
        if rx2 > rx1 and ry2 > ry1:
            regions.append((rx1, ry1, rx2, ry2))
    return regions


def pixelate(frame: np.ndarray, regions, blocks: int = 6) -> np.ndarray:
    """Pixelise chaque région en place (environ `blocks` blocs sur le petit côté)."""
    for x1, y1, x2, y2 in regions:
        roi = frame[y1:y2, x1:x2]
        rh, rw = roi.shape[:2]
        scale = blocks / max(1, min(rh, rw))
        small = cv2.resize(roi, (max(1, int(rw * scale)), max(1, int(rh * scale))),
                           interpolation=cv2.INTER_AREA)
        frame[y1:y2, x1:x2] = cv2.resize(small, (rw, rh), interpolation=cv2.INTER_NEAREST)
    return frame


def anonymize(frame: np.ndarray, dets, **kwargs) -> np.ndarray:
    """Copie de l'image avec toutes les têtes pixelisées."""
    return pixelate(frame.copy(), head_regions(dets, frame.shape, **kwargs))


def save_snapshot(frame: np.ndarray, dets, event, out_dir: Path, max_width: int = 1280) -> str:
    """Enregistre la capture floutée d'un événement (boîte de la violation en rouge)."""
    img = anonymize(frame, dets)
    x1, y1, x2, y2 = map(int, event.bbox)
    thick = max(2, img.shape[1] // 400)
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), thick)
    cv2.putText(img, f"{event.cls} ({event.severity})", (x1, max(30, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, thick / 3, (0, 0, 255), thick)
    if img.shape[1] > max_width:                     # capture légère (pas de 4K)
        img = cv2.resize(img, (max_width, int(img.shape[0] * max_width / img.shape[1])))
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{event.event_id}.jpg"
    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return str(path)
