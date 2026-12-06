"""Tests unitaires de la brique 2b : confirmation temporelle et événements JSON."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "services" / "vision"))

from detector import Detection  # noqa: E402
from events import ViolationConfirmer, iou  # noqa: E402

FPS = 10
BOX = (100.0, 100.0, 200.0, 300.0)


def det(cls="no_helmet", tid=1, box=BOX, conf=0.5):
    return Detection(track_id=tid, cls=cls, conf=conf, xyxy=box)


def feed(confirmer, frames):
    """Envoie une liste de listes de détections (une par image à 10 img/s) ; renvoie les événements."""
    events = []
    for i, dets in enumerate(frames):
        events += confirmer.update(i / FPS, dets)
    return events


def test_iou():
    assert iou(BOX, BOX) == 1.0
    assert iou(BOX, (300, 300, 400, 400)) == 0.0


def test_violation_persistante_confirmee_une_seule_fois():
    events = feed(ViolationConfirmer(), [[det()]] * 30)       # 3 s de violation continue
    assert len(events) == 1
    ev = events[0]
    assert ev.cls == "no_helmet" and ev.severity == "haute" and ev.track_id == 1
    assert 0.5 <= ev.video_time_s <= 1.0                        # délai de confirmation < 2 s


def test_detection_isolee_ignoree():
    # une seule image sur 10 : bruit, pas d'alerte (même en tout début de vidéo)
    frames = [[det()] if i % 10 == 0 else [] for i in range(50)]
    assert feed(ViolationConfirmer(), frames) == []


def test_violation_trop_courte_ignoree():
    frames = [[det()]] * 4 + [[]] * 20                          # 0,4 s seulement
    assert feed(ViolationConfirmer(), frames) == []


def test_classe_non_violation_ignoree():
    assert feed(ViolationConfirmer(), [[det(cls="helmet")]] * 30) == []


def test_changement_id_meme_personne_deduplique():
    # ByteTrack passe de l'ID 1 à l'ID 84 au même endroit : une seule alerte
    frames = [[det(tid=1)]] * 20 + [[det(tid=84, box=(105, 102, 205, 305))]] * 20
    assert len(feed(ViolationConfirmer(), frames)) == 1


def test_deux_personnes_distinctes_deux_alertes():
    other = (600.0, 100.0, 700.0, 300.0)
    frames = [[det(tid=1), det(tid=2, box=other)]] * 20
    assert {e.track_id for e in feed(ViolationConfirmer(), frames)} == {1, 2}


def test_nouvelle_alerte_apres_cooldown():
    c = ViolationConfirmer(cooldown_s=2.0)
    frames = [[det(tid=1)]] * 10 + [[]] * 30 + [[det(tid=2)]] * 10   # retour après 3 s
    assert len(feed(c, frames)) == 2


def test_evenement_json():
    ev = feed(ViolationConfirmer(camera_id="cam-test"), [[det(cls="no_vest")]] * 10)[0]
    data = json.loads(ev.to_json())
    assert data["type"] == "ppe_violation" and data["camera_id"] == "cam-test"
    assert data["severity"] == "moyenne" and data["snapshot"] is None
    assert set(data) >= {"event_id", "timestamp", "bbox", "conf", "track_id"}
