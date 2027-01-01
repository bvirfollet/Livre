"""Contrôles de l'instrument (Journal §51) : en très grande dimension, issue connue."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import comparaison_deux_grains as g  # noqa: E402


def test_lecture_juste_sans_charge():
    suite = g.Suite(8192, 1, np.random.default_rng(0))
    for grains in (g.GRAINS, (1,)):
        assert g.essai(suite, grains)[:, 0].mean() > 0.98


def test_les_proches_demandent_plus_de_grains():
    L = g.essai(g.Suite(8192, 4, np.random.default_rng(1)), g.GRAINS)
    assert L[L[:, 4] <= 2, 1].mean() > L[L[:, 4] >= 4, 1].mean()
