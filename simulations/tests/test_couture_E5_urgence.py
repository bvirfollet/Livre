"""Contrôles de l'instrument (Journal §55) : reprise par l'autre occurrence, en très grande dimension."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import couture_E5 as c  # noqa: E402
import couture_E5_contexte as k  # noqa: E402
import couture_E5_urgence as u  # noqa: E402


def memoire(paires, nb):
    rng = np.random.default_rng(0)
    return c.vivre(u.Memoire(8192, 2, nb, rng, 0.25), paires, rng)


def test_cycle_a_quatre_compose_depuis_tout_contexte():
    L = u.questions(memoire(k.CYCLE4, 4), [(i, (i + 2) % 4, (i + 3) % 4) for i in range(4)], u.e.g.GRAINS)
    assert list(L[:, 1]) == [1, 1, 1, 1]


def test_chaines_etrangeres_restent_sans_reponse():
    assert memoire(k.DEUX, 8).comparer(0, 4, 5, u.e.g.GRAINS)[0] is None
