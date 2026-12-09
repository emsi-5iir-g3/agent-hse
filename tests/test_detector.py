"""Tests unitaires de la brique 2a (sans GPU ni modèle)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "services" / "vision"))

from detector import Detection, attach_to_person, filter_detections, load_config, min_conf  # noqa: E402
from events import ViolationConfirmer  # noqa: E402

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


# --- brique 2e : rattachement des violations à la personne -------------------

def box_det(cls, box, tid):
    return Detection(track_id=tid, cls=cls, conf=0.6, xyxy=box)


def test_violation_prend_l_id_et_la_boite_de_la_personne():
    person = box_det("Person", (100, 100, 200, 400), tid=3)
    out = attach_to_person([person, box_det("no_helmet", (130, 100, 170, 140), tid=57)])
    viol = out[1]
    assert viol.track_id == 3 and viol.xyxy == person.xyxy
    assert viol.meta["violation_bbox"] == [130, 100, 170, 140]


def test_violation_sans_personne_inchangee():
    v = box_det("no_vest", (500, 500, 550, 560), tid=8)
    assert attach_to_person([box_det("Person", (0, 0, 100, 300), tid=1), v])[1] is v


def test_personne_non_suivie_ignoree():
    v = box_det("no_helmet", (10, 10, 40, 40), tid=8)
    assert attach_to_person([box_det("Person", (0, 0, 100, 300), tid=None), v])[1] is v


def test_choix_de_la_personne_la_plus_proche():
    # deux personnes se chevauchent : la tête est entièrement dans les deux,
    # on choisit la plus petite boîte (la plus ajustée)
    grande = box_det("Person", (0, 0, 400, 800), tid=1)
    petite = box_det("Person", (100, 50, 200, 350), tid=2)
    out = attach_to_person([grande, petite, box_det("no_helmet", (130, 50, 170, 90), tid=9)])
    assert out[2].track_id == 2


def test_classes_non_epi_inchangees():
    f = box_det("forklift", (100, 100, 200, 200), tid=5)
    assert attach_to_person([box_det("Person", (0, 0, 300, 300), tid=1), f])[1] is f


def test_changements_d_id_de_la_violation_une_seule_alerte():
    # cas réel de la vidéo 13762706 : l'ID de no_helmet change à chaque image,
    # mais la personne garde l'ID 3 -> une seule alerte
    c, events = ViolationConfirmer(), []
    for i in range(40):
        person = box_det("Person", (100 + i, 100, 200 + i, 400), tid=3)
        viol = box_det("no_helmet", (130 + i, 100, 170 + i, 140), tid=100 + i)
        events += c.update(i / 10, attach_to_person([person, viol]))
    assert len(events) == 1 and events[0].track_id == 3


def test_pas_de_rattachement_a_une_personne_qui_porte_l_equipement():
    # cas réel de test.mp4 : la boîte no_vest d'une personne non détectée tombe dans
    # la grande boîte d'un voisin qui porte un gilet -> on ne la lui attribue pas
    voisin = box_det("Person", (400, 100, 1200, 700), tid=2)
    gilet = box_det("vest", (750, 350, 1050, 700), tid=4)
    v = box_det("no_vest", (1000, 450, 1200, 700), tid=7)
    assert attach_to_person([voisin, gilet, v])[2] is v


def test_gants_et_sans_gants_compatibles():
    # un gant mis et l'autre non : la violation no_gloves reste rattachée
    p = box_det("Person", (0, 0, 300, 600), tid=1)
    out = attach_to_person([p, box_det("gloves", (10, 300, 60, 350), 5),
                            box_det("no_gloves", (240, 300, 290, 350), 6)])
    assert out[2].track_id == 1
