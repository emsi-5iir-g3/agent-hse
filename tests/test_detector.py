"""Tests unitaires de la brique 2a (sans GPU ni modèle)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "services" / "vision"))

from detector import Detection, filter_detections, load_config, min_conf  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def det(cls, conf, tid=1):
    return Detection(track_id=tid, cls=cls, conf=conf, xyxy=(0, 0, 10, 10))


def test_seuil_par_classe_garde_violation_basse_confiance():
    # no_vest à 0,18 passe (seuil 0,15) alors qu'une classe normale à 0,18 est rejetée
    dets = [det("no_vest", 0.18), det("helmet", 0.18)]
    kept = filter_detections(dets, {"no_vest": 0.15}, default_conf=0.25)
    assert [d.cls for d in kept] == ["no_vest"]


def test_seuil_inclusif():
    kept = filter_detections([det("no_helmet", 0.24)], {"no_helmet": 0.24}, 0.25)
    assert len(kept) == 1


def test_classe_inconnue_utilise_seuil_par_defaut():
    dets = [det("forklift", 0.30), det("forklift", 0.20)]
    kept = filter_detections(dets, {}, default_conf=0.25)
    assert [d.conf for d in kept] == [0.30]


def test_is_violation():
    assert det("no_helmet", 0.9).is_violation
    assert not det("helmet", 0.9).is_violation


def test_config_du_depot():
    cfg = load_config(ROOT / "configs" / "vision.yaml")
    assert cfg["model_uri"] == "models:/ppe-detector@production"
    assert min_conf(cfg) == 0.15     # le modèle tourne au seuil le plus bas
    assert cfg["class_conf"]["no_helmet"] < cfg["default_conf"]
