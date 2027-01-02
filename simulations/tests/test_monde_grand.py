"""Contrôles de l'instrument (Journal §78) : lois exactes du grand monde et indices des parents."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import monde_grand as g  # noqa: E402


def test_probabilites_exactes_contre_tirages():
    m = g.Monde(74001)
    rng = np.random.default_rng(0)
    S = np.array([m.tirer(rng) for _ in range(100000)])
    i, j = m.paires[0][0]
    for attrs in ([i, j], [i, j, 5 if 5 not in (i, j) else 6]):
        for vals in ([1] * len(attrs), [0, 1, 1][:len(attrs)]):
            exact = m.proba(np.array([attrs]), np.array([vals]))[0]
            assert abs(np.all(S[:, attrs] == vals, axis=1).mean() - exact) < 0.01


def test_parents_distincts_et_symetriques():
    assert g.parent_paire(3, 1, 7, 0) == g.parent_paire(7, 0, 3, 1)
    a, c = np.array(g.PAIRES_ATTR).T
    tous = np.concatenate([g.parent_paire(a, va, c, vc) for va in (0, 1) for vc in (0, 1)])
    assert sorted(tous) == list(range(2 * g.NA, g.PARENTS))
