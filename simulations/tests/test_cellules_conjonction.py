"""Contrôles de l'instrument (Journal §73) : comptes des cellules, symbole, oubli, rappel."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import cellules_conjonction as cc  # noqa: E402


def test_symbole_cree_a_sigma_et_compte_ensuite():
    m = cc.Cellules(3)
    v = next(i for i, (a, val) in enumerate(cc.b.CONTEXTES) if a == (0, 1, 2) and val == (1, 1, 1))
    for _ in range(3):
        m.voir_scene(255)
    assert m.symbole[v] and m.n_s[v] == 0
    m.voir_scene(255)
    assert m.n_s[v] == 1 and m.f[cc.TRIPLETS[v]] == 4


def test_oubli_coupe_cellules_et_symboles():
    m = cc.Cellules(2)
    m.voir_scene(0)
    m.voir_scene(0)
    for _ in range(3):
        m.oublier()
    assert not m.f.any() and not m.symbole.any()


def test_examen_un_attribut_comme_le_calcul_exact():
    """Comptes égaux aux fréquences vraies : mêmes scores que le §60 à m = 1."""
    joint = cc.b.monde(30001)
    m = cc.Cellules(3)
    m.f = cc.ACTIVE @ joint
    _, beaucoup = m.reponses_E1()
    import explo_m_places_E1 as exact
    qfb, qb = exact.ressemblances(joint, 1)
    cible, temoin, _, _ = cc.b.banc(joint)
    k = cible | temoin
    assert np.array_equal(beaucoup[k], (qfb > qb * (1 + 1e-12)).astype(float)[k])


def test_rappel_aval_chaine_et_cycle():
    rng = np.random.default_rng(0)
    g = np.zeros((16, 16))
    for u, v in cc.ru.PAIRES:
        g[u, v] = 1
    theta = cc.g.RAPIDE * 2.0 ** -rng.uniform(0, cc.g.OCTAVES, 256) * rng.choice((-1, 1), 256)
    r = cc.Rappel(g, cc.ru.CYCLE[0], theta, rng)
    assert np.allclose(r.accord[cc.ru.CYCLE[3]], np.exp(3j * theta))
    assert r.premier(cc.ru.CYCLE[2], cc.ru.CYCLE[3])[0] == 1.0
    assert not r.atteint[cc.ru.CHAINE[3]]
