"""Contrôles de l'instrument (Journal §61) : oubli, revu, lecture des scènes, réponses E1 sans examen partiel."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import reserve_unique as r  # noqa: E402


def etat(bits):
    return [r.el(a, v) for a, v in enumerate(bits)]


def test_revu_renforce_et_oubli_supprime():
    m = r.Reserve(512, 2, np.random.default_rng(0))
    m.voir_scene(etat([1] * 8))
    m.voir_scene(etat([1] * 8))
    m.voir_scene(etat([1] * 7 + [0]))
    assert list(m.forces_scenes) == [2, 1]
    m.oublier()
    m.oublier()                                    # la scène vue une fois tombe sous le seuil
    assert list(m.forces_scenes) == [0.5]
    assert list(np.flatnonzero(m.presents()[0])) == etat([1] * 8)


def test_suite_cousue_dans_l_ordre():
    m = r.Reserve(4096, 2, np.random.default_rng(0))
    for x, y in [(1, 3), (3, 5), (5, 7), (1, 3)]:
        m.coudre(x, y)
    assert len(m.suites) == 1 and m.forces == [4]
    assert m.comparer(1, 5, 7, r.u.e.g.GRAINS)[0] == 1.0


def test_examen_complet_redonne_la_reference():
    """Mémoire portant les fréquences exactes, m = 3 : la réponse à nombreuses traces est la référence."""
    joint = r.b.monde(30001)
    presents = np.zeros((256, 16), bool)
    for i, e in enumerate(r.b.X):
        presents[i, etat(e)] = True
    _, beaucoup = r.reponses_E1(presents, joint, 3)
    assert all(j == t for j, t in r.cases_E1(joint, beaucoup))
