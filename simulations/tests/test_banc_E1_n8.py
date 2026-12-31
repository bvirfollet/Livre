"""Contrôles du banc E1 à 8 attributs : le calcul vectorisé redonne le calcul direct."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import banc_E1_n8 as b  # noqa: E402


def proba(joint, valeurs):
    masque = np.ones(len(b.X), bool)
    for a, val in valeurs:
        masque &= b.X[:, a] == val
    return joint[masque].sum()


def test_dimensions():
    assert (len(b.X), len(b.CONTEXTES), len(b.PAIRES)) == (256, 448, 56)
    assert b.LIBRE.sum() == 56 * 160


def test_banc_vectorise_egal_au_calcul_direct():
    joint = b.monde(1)
    assert np.isclose(joint.sum(), 1) and joint.min() >= 0
    cible, temoin, ref, ignore = b.banc(joint)
    rng = np.random.default_rng(0)
    libres = np.argwhere(b.LIBRE)
    for i, j in libres[rng.choice(len(libres), 300, replace=False)]:
        (F, B), (a, val) = b.PAIRES[j], b.CONTEXTES[i]
        v = tuple(zip(a, val))
        pv = proba(joint, v)
        pf = proba(joint, v + ((F, 1),)) / pv
        pb = proba(joint, v + ((B, 1),)) / pv
        mf, mb = proba(joint, ((F, 1),)), proba(joint, ((B, 1),))
        base = pb / mb <= 1 / b.KAPPA + b.EPS
        assert cible[i, j] == (base and pf / mf >= b.KAPPA - b.EPS and pf > pb)
        assert temoin[i, j] == (base and pf / mf <= 1 + b.EPS)
        c = proba(joint, v + ((F, 1), (B, 1))) / proba(joint, v + ((B, 1),))
        g = proba(joint, ((F, 1), (B, 1))) / mb
        assert ref[i, j] == (c > g + b.EPS)
        assert ignore[i, j] == (pf > mf + b.EPS)
