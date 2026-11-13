import numpy as np

from funeria.proposer import resultats
from funeria.proposer.evaluate import solid_labels


def ring_volume():
    """Un os en anneau (4 voxels d'épaisseur) qui contient un petit os n° 2."""
    gt = np.zeros((6, 40, 40), np.uint8)
    gt[:, 5:35, 5:35] = 1
    gt[:, 9:31, 9:31] = 0
    gt[:, 15:20, 15:20] = 2
    return gt


def test_solid_labels_bouche_les_trous_sans_ecraser_les_autres_os():
    gt = ring_volume()
    solid = solid_labels(gt)
    assert (solid == 2).sum() == (gt == 2).sum()
    assert (solid[:, 15:20, 15:20] == 2).all()
    assert (solid == 1).sum() == 30 * 30 * 6 - (gt == 2).sum()
    assert ((solid > 0) | (gt == 0)).all()          # le GT d'origine est conservé


def test_compare_distingue_gt_brut_et_gt_plein():
    gt = ring_volume()
    pred = np.zeros_like(gt)
    pred[:, 5:35, 5:35] = 1                          # masque plein sur l'os en anneau
    (row,) = resultats.compare({"plein": pred}, gt)
    assert row[:4] == ("plein", 1, "0/1", "1/1")     # IoU 0,46 contre le GT brut, 0,97 contre le plein


def test_table_lit_les_sorties(tmp_path, monkeypatch):
    class Region:
        labels = ring_volume()

        def close(self):
            pass

    pred = np.zeros_like(Region.labels)
    pred[:, 5:35, 5:35] = 1
    (tmp_path / "R9" / "plein").mkdir(parents=True)
    np.save(tmp_path / "R9" / "plein" / "labels.npy", pred)
    (tmp_path / "R9" / "figures").mkdir()            # dossier sans labels.npy : ignoré
    monkeypatch.setattr(resultats, "OUT_ROOT", tmp_path)
    monkeypatch.setattr(resultats, "REGIONS", {"R9": object()})
    monkeypatch.setattr(resultats, "load_region", lambda resolution, crop: Region())
    lines = resultats.table("R9")
    assert len(lines) == 3 and lines[2].startswith("| plein | 1 | 0/1 | 1/1 |")
