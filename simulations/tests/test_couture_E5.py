"""Contrôles de l'instrument (Journal §32.3) : en grande dimension et rangs bien séparés, issue connue."""
import numpy as np

from scripts import couture_E5 as c


def memoire(paires, nb, graine):
    rng = np.random.default_rng(graine)
    return c.vivre(c.Memoire(2048, 2.5, nb, rng), paires, rng)


def test_chaine_cousue_en_une_suite_ordonnee():
    for graine in range(5):
        m = memoire([(i, i + 1) for i in range(6)], 7, graine)
        assert len(m.suites) == 1 and m.tailles[0] == 7
        assert all(m.precede(x, y) == 1 and m.precede(y, x) == 0 for x in range(7) for y in range(x + 1, 7))


def test_cycle_conserve_les_trois_precedences():
    for graine in range(5):
        m = memoire([(0, 1), (1, 2), (2, 0)], 3, graine)
        assert [m.precede(x, y) for x, y in ((0, 1), (1, 2), (2, 0))] == [1, 1, 1]


def test_chaines_sans_lien_sans_preference():
    m = memoire([(0, 1), (1, 2), (3, 4), (4, 5)], 6, 0)
    assert len(m.suites) == 2
    assert all(m.precede(x, y) == 0.5 for x in range(3) for y in range(3, 6))
