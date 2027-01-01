"""Contrôle de l'instrument (Journal §39) : coudre avec les rangs rapides donne la structure exacte."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import couture_E5 as c  # noqa: E402
import couture_E5_attention as a  # noqa: E402
import couture_E5_contexte as k  # noqa: E402


def test_chaine_exacte_malgre_des_rangs_lents():
    for graine in range(3):
        rng = np.random.default_rng(graine)
        m = c.vivre(a.Memoire(4096, 0.15, 9, rng, 0.5), k.CHAINE, rng)
        assert len(m.suites) == 1 and m.tailles[0] == 9
        assert m.bande is m.ecriture
