"""Contrôles de l'instrument (Journal §44) : issues connues."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import couture_E5 as c  # noqa: E402
import couture_E5_contexte as k  # noqa: E402
import couture_E5_pas as p  # noqa: E402


def memoire(w, K, graine=0):
    rng = np.random.default_rng(graine)
    return c.vivre(p.Memoire(4096, w, 4, rng, 0.25, K), k.CYCLE4, rng)


def test_derouler_exact_si_les_pas_suffisent():
    m = memoire(0.15, 0.0)
    assert [m.derouler(0, 2, 3, n) for n in (1, 2, 8)] == [(None, 1), (1.0, 2), (1.0, 2)]


def test_sans_pas_disponible_a_K_1():
    m = memoire(0.15, 1.0)
    assert all(m.repondre(i, (i + 2) % 4, (i + 3) % 4)[1] == 0 for i in range(4))
    assert m.bande is m.ecriture and m.lecture_K == 0.0


def test_rangs_nets_reponse_juste_directe_ou_deroulee():
    """Sans pas si les éléments demandés sont devant le contexte dans la suite cousue, deux pas sinon."""
    for graine in range(5):
        m = memoire(2.0, 0.0, graine)
        for i in range(4):
            r, pas = m.repondre(i, (i + 2) % 4, (i + 3) % 4)
            assert r == 1.0 and pas in (0, 2)
