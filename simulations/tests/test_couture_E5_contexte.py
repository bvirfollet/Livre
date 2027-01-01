"""Contrôles de l'instrument (Journal §36) : en grande dimension et rangs bien séparés, issue connue."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import couture_E5 as c  # noqa: E402
import couture_E5_contexte as k  # noqa: E402


def memoire(paires, nb, graine):
    rng = np.random.default_rng(graine)
    return c.vivre(k.Memoire(2048, 2.5, nb, rng), paires, rng)


def test_chaine_juste_depuis_le_depart():
    for graine in range(5):
        m = memoire(k.CHAINE, 9, graine)
        assert len(m.suites) == 1 and m.tailles[0] == 9
        assert all(m.depuis(0, x, y) == 1 and m.depuis(0, y, x) == 0 for x in range(2, 8) for y in range(x + 1, 8))


def test_cycle_depend_du_point_de_depart():
    for graine in range(5):
        m = memoire(k.CYCLE, 3, graine)
        assert [m.depuis(a, b, e) for a, b, e in ((0, 1, 2), (1, 2, 0), (2, 0, 1))] == [1, 1, 1]


def test_cycle_a_quatre_relation_composee():
    for graine in range(5):
        m = memoire(k.CYCLE4, 4, graine)
        assert [m.depuis(a, (a + 2) % 4, (a + 3) % 4) for a in range(4)] == [1, 1, 1, 1]


def test_sans_lien():
    m = memoire(k.DEUX, 8, 0)
    assert all(m.depuis(0, x, y) == 0.5 for x in range(4, 8) for y in range(4, 8) if x != y)
