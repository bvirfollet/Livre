"""Contrôles (Journal §66) : l'issue se démontre à la main, on vérifie l'instrument sur des ordres de vécu tirés."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from rappel_imbrique import Suites  # noqa: E402

ORDRES = 300


def vivre(paires, graine, repetitions=5):
    s = Suites()
    for k in np.random.default_rng(graine).permutation(np.repeat(np.arange(len(paires)), repetitions)):
        s.vivre(*paires[k])
    return s


@pytest.mark.parametrize("longueur", [3, 8, 9, 16, 40])
def test_chaine_depuis_le_debut(longueur):
    paires = [(i, i + 1) for i in range(longueur - 1)]
    for g in range(ORDRES if longueur < 20 else 30):
        s = vivre(paires, g)
        assert all(len(m) <= 4 for m in s.membres.values())
        faux = [(x, y) for x in range(1, longueur) for y in range(x + 1, longueur)
                if s.premier(0, x, y) != 1 or s.premier(0, y, x) != 0]
        assert not faux, (g, faux[:5])


def test_cycle_a_quatre_depuis_tout_contexte():
    paires = [(0, 1), (1, 2), (2, 3), (3, 0)]
    for g in range(ORDRES):
        s = vivre(paires, g)
        assert all(s.premier(a, (a + 2) % 4, (a + 3) % 4) == 1 for a in range(4)), g


def test_chaines_etrangeres_restent_sans_reponse():
    paires = [(0, 1), (1, 2), (2, 3), (4, 5), (5, 6), (6, 7)]
    for g in range(ORDRES):
        s = vivre(paires, g)
        assert all(s.premier(0, x, y) is None for x in range(4, 8) for y in range(4, 8) if x != y), g
