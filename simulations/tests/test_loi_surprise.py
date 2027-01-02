"""Contrôles de l'instrument (Journal §76) : table calculée à la main (§75) et inclusion."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import loi_surprise as ls  # noqa: E402


def test_table_a_la_main():
    m = ls.Loi(1, 1, ("surprise", 0.5))
    m.n[0], m.w[0, 0], m.v[0, 0] = 1000, 0.2, 0.16
    vu = []
    for _ in range(3):
        m.vivre(np.array([0]), np.array([1.0]))
        vu.append((round(float(m.alpha[0]), 2), round(float(m.w[0, 0]), 2)))
    assert vu == [(0.4, 0.52), (0.61, 0.81), (0.56, 0.92)]


def test_inclusion_conservee_sous_un_meme_parent():
    m = ls.Loi(1, 2, ("surprise", 0.1))
    rng = np.random.default_rng(0)
    for t in range(3000):
        b = rng.random() < (0.9 if t < 1500 else 0.1)
        fb = b and rng.random() < 0.5
        m.vivre(np.array([0]), np.array([float(b), float(fb)]))
        assert m.w[0, 1] <= m.w[0, 0] + 1e-12


def test_premier_cas_fixe_l_estimation():
    m = ls.Loi(1, 2, ("surprise", 0.01))
    m.vivre(np.array([0]), np.array([1.0, 0.0]))
    assert list(m.w[0]) == [1.0, 0.0]
