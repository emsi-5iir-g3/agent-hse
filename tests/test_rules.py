"""Tests unitaires de la brique 2d : zones interdites et proximité piéton-chariot."""
import json
import sys
from pathlib import Path

from shapely.geometry import Polygon

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "services" / "vision"))

from detector import Detection  # noqa: E402
from events import ViolationConfirmer  # noqa: E402
from rules import Zone, feet, forklift_proximity, load_zones, zone_intrusions  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SHAPE = (1000, 1000, 3)                       # image 1000 x 1000 px
ZONE = Zone("quai", Polygon([(0.5, 0.5), (1, 0.5), (1, 1), (0.5, 1)]), "haute")


def person(box, tid=1):
    return Detection(track_id=tid, cls="Person", conf=0.9, xyxy=box)


def forklift(box):
    return Detection(track_id=99, cls="forklift", conf=0.9, xyxy=box)


# --- pieds -------------------------------------------------------------------

def test_pieds_bas_centre_de_la_boite():
    assert feet(person((100, 100, 200, 500)), 1000) == (150, 500)


def test_pieds_hors_champ_inconnus():
    assert feet(person((100, 100, 200, 1000)), 1000) is None


# --- zones -------------------------------------------------------------------

def test_intrusion_si_pieds_dans_la_zone():
    hits = zone_intrusions([person((600, 300, 700, 700))], [ZONE], SHAPE)
    assert len(hits) == 1 and hits[0].cls == "zone_intrusion"
    assert hits[0].meta == {"zone": "quai", "severity": "haute"}


def test_pas_d_intrusion_si_seule_la_tete_est_dans_la_zone():
    # le corps chevauche la zone mais les pieds (y = 450) sont au-dessus
    assert zone_intrusions([person((600, 100, 700, 450))], [ZONE], SHAPE) == []


def test_pas_d_intrusion_si_pieds_hors_champ():
    assert zone_intrusions([person((600, 300, 700, 1000))], [ZONE], SHAPE) == []


def test_zones_relatives_independantes_de_la_resolution():
    # même position relative en 4K : même résultat
    hits = zone_intrusions([person((2300, 600, 2700, 1400))], [ZONE], (2160, 3840, 3))
    assert len(hits) == 1


def test_fichier_zones_du_depot():
    zones = load_zones(ROOT / "configs" / "zones.json", "cam-01")
    assert zones and all(z.polygon.is_valid for z in zones)
    assert load_zones(ROOT / "configs" / "zones.json", "camera-inconnue") == []


def test_fichier_zones_absent(tmp_path):
    assert load_zones(tmp_path / "absent.json", "cam-01") == []


# --- proximité chariot --------------------------------------------------------

def test_pieton_proche_du_chariot():
    # personne de 400 px, pieds en x = 350, chariot à partir de x = 450 : 100 px -> 0,25 hauteur
    hits = forklift_proximity([person((300, 300, 400, 700)), forklift((450, 400, 800, 700))], SHAPE)
    assert len(hits) == 1 and hits[0].meta["distance_hauteurs_personne"] == 0.25


def test_pieton_loin_du_chariot():
    hits = forklift_proximity([person((0, 300, 100, 700)), forklift((700, 400, 900, 700))], SHAPE)
    assert hits == []


def test_conducteur_ignore():
    # personne entièrement dans la boîte du chariot
    hits = forklift_proximity([person((550, 420, 650, 650)), forklift((500, 400, 800, 700))], SHAPE)
    assert hits == []


def test_pas_de_chariot_pas_d_alerte():
    assert forklift_proximity([person((300, 300, 400, 700))], SHAPE) == []


# --- de bout en bout avec la confirmation -------------------------------------

def test_intrusion_confirmee_devient_evenement():
    c = ViolationConfirmer()
    events = []
    for i in range(20):                                   # 2 s à 10 img/s dans la zone
        events += c.update(i / 10, zone_intrusions([person((600, 300, 700, 700))], [ZONE], SHAPE))
    assert len(events) == 1
    ev = json.loads(events[0].to_json())
    assert ev["type"] == "zone_intrusion" and ev["severity"] == "haute"
    assert ev["details"] == {"zone": "quai"}
