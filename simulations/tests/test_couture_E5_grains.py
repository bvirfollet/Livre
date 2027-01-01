"""Contrôles de l'instrument (Journal §53) : en très grande dimension, issue connue."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import couture_E5 as c  # noqa: E402
import couture_E5_contexte as k  # noqa: E402
import couture_E5_grains as e  # noqa: E402


def memoire(paires, nb, m):
    rng = np.random.default_rng(0)
    return c.vivre(e.Memoire(8192, m, nb, rng, 0.25), paires, rng)


def test_chaine_exacte_et_comparee_juste():
    for m in (1, 4):
        chaine = memoire(k.CHAINE, 9, m)
        assert len(chaine.suites) == 1 and chaine.tailles[0] == 9
        L = e.questions(chaine, [(0, x, x + d) for d in (2, 3, 4) for x in range(2, 8 - d)], e.g.GRAINS)
        assert L[:, 0].mean() > 0.95


def test_chaines_etrangeres_sans_reponse():
    deux = memoire(k.DEUX, 8, 2)
    assert deux.comparer(0, 4, 5, e.g.GRAINS)[0] is None
