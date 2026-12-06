"""Tests unitaires de la brique 2c : floutage des têtes et captures."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "services" / "vision"))

from detector import Detection  # noqa: E402
from events import Event  # noqa: E402
from privacy import anonymize, head_regions, save_snapshot  # noqa: E402


def det(cls, box):
    return Detection(track_id=1, cls=cls, conf=0.9, xyxy=box)


def noisy_frame(h=400, w=600, seed=0):
    """Image aléatoire : beaucoup de détails, pour vérifier que la pixelisation les efface."""
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)


def test_region_tete_haut_de_la_personne():
    (x1, y1, x2, y2), = head_regions([det("Person", (100, 100, 200, 300))], (400, 600, 3))
    assert y1 <= 100 and 175 <= y2 <= 185        # ~40 % de la hauteur (200 px)
    assert x1 < 100 and x2 > 200                  # légèrement élargie


def test_casque_couvre_le_visage_en_dessous():
    # casque de 40 px de haut : la zone doit descendre d'au moins 40 px sous le casque
    (_, y1, _, y2), = head_regions([det("helmet", (100, 100, 150, 140))], (400, 600, 3))
    assert y1 < 100 and y2 >= 140 + 40


def test_regions_bornees_a_l_image():
    regions = head_regions([det("helmet", (0, 0, 50, 50)), det("Person", (550, 350, 600, 400))],
                           (400, 600, 3))
    for x1, y1, x2, y2 in regions:
        assert 0 <= x1 < x2 <= 600 and 0 <= y1 < y2 <= 400


def test_classes_hors_tete_non_floutees():
    assert head_regions([det("vest", (0, 0, 100, 100)), det("forklift", (0, 0, 50, 50))],
                        (400, 600, 3)) == []


def test_pixelisation_efface_les_details_et_rien_d_autre():
    frame = noisy_frame()
    out = anonymize(frame, [det("Person", (100, 100, 200, 300))])
    x1, y1, x2, y2 = head_regions([det("Person", (100, 100, 200, 300))], frame.shape)[0]
    # dans la zone : peu de couleurs distinctes (gros blocs) au lieu de milliers
    assert len(np.unique(out[y1:y2, x1:x2].reshape(-1, 3), axis=0)) <= 100
    # hors de la zone : image intacte, et l'original n'est pas modifié
    assert np.array_equal(out[350:, 400:], frame[350:, 400:])
    assert not np.array_equal(out, frame)


def test_snapshot_ecrit_et_redimensionne(tmp_path):
    frame = noisy_frame(1080, 1920)
    ev = Event(type="ppe_violation", cls="no_helmet", severity="haute", track_id=1,
               camera_id="cam-test", video_time_s=1.0, timestamp="2026-01-01T00:00:00+00:00",
               conf=0.8, bbox=[100, 100, 300, 300])
    path = save_snapshot(frame, [det("Person", (100, 100, 300, 700))], ev, tmp_path)
    img = cv2.imread(path)
    assert Path(path).name == f"{ev.event_id}.jpg"
    assert img.shape[1] == 1280                   # pas de capture 4K / Full HD stockée
