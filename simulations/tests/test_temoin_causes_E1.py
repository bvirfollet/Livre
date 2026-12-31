"""Contrôles des témoins classiques en ligne : instrument, pas résultat."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import banc_E1_n8 as b  # noqa: E402
import temoin_causes_E1 as t  # noqa: E402


def test_nombre_de_parametres():
    assert t.K_MAX * b.N + t.K_MAX - 1 == 107
    assert t.PHI.shape == (256, 92)


def test_lois_normalisees_et_poids_conserves():
    for nom, classe in t.MODELES.items():
        m = classe(1, 0.05, 1.0 if nom == "causes_surprise" else 0.0)
        for i in np.random.default_rng(0).integers(0, 256, 200):
            m.apprend(i)
        q = m.loi()
        assert np.isclose(q.sum(), 1) and q.min() >= 0
        if isinstance(m, t.Causes):
            assert np.isclose(m.pi.sum(), 1)


def test_monde_a_deux_causes_retrouve():
    """Monde de la forme exacte de la règle : la loi apprise s'en approche."""
    theta = np.full((2, b.N), 0.1)
    theta[0, :4] = theta[1, 4:] = 0.9
    vrai = np.where(b.X[:, None, :], theta, 1 - theta).prod(axis=2) @ np.array([0.5, 0.5])
    m = t.Causes(3, 0.03, 0.0)
    depart = t.kl(vrai, m.loi())
    for i in np.random.default_rng(1).choice(256, 6000, p=vrai / vrai.sum()):
        m.apprend(i)
    assert t.kl(vrai, m.loi()) < 0.15 < depart


def test_lecture_de_la_loi_vraie_exacte():
    vrai = b.monde(2)
    r = t.mesures(vrai, vrai, np.ones(256))
    assert r["kl"] == 0 and r["err_c"] == 0
    assert all(j == n for cote in r["e1"] for j, n in cote)
    assert all(j == n for j, n in r["garde"])
