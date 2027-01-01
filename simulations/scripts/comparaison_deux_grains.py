"""Comparer deux éléments d'une suite au grain que l'on choisit, du gros au fin (Journal §51). Exploratoire.

La suite est écrite d'avance : seule la comparaison est à l'épreuve. Approximations numériques provisoires : recherche
du maximum sur une grille de places couvrant toute la suite.

Usage : OMP_NUM_THREADS=1 python scripts/comparaison_deux_grains.py
"""
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

NB, GRAINS, RAPIDE, OCTAVES, MARGE = 9, (16, 8, 4, 2, 1), 2.0, 5, 8
DIMS, BATTEMENTS, MONDES, GRAINE = (64, 128, 256, 512), (1, 2, 4, 8), 500, 50000
OUT = Path(__file__).resolve().parents[1] / "docs" / "results" / "comparaison_deux_grains.json"


class Suite:
    def __init__(self, n, m, rng):
        self.n, self.m, self.rng = n, m, rng
        self.theta = RAPIDE * 2.0 ** -rng.uniform(0, OCTAVES, n) * rng.choice((-1, 1), n)
        x = np.exp(1j * rng.uniform(-np.pi, np.pi, (NB, n)))
        places = np.arange(NB * m)
        s = (np.exp(1j * np.outer(places, self.theta)) * x[places // m]).sum(axis=0)
        self.accord = x.conj() * s                                      # (éléments, composantes)

    def ordre(self, x, y, composantes, k, decalage):
        """1 : x avant y ; 0 : après ; None : même case."""
        grille = np.arange(-MARGE + decalage, NB * self.m + MARGE, k)
        profils = (np.exp(-1j * np.outer(grille, self.theta[composantes])) @ self.accord[[x, y]][:, composantes].T).real
        px, py = grille[profils.argmax(axis=0)]
        return None if px == py else float(px < py)

    def comparer(self, x, y, grains):
        """(réponse, grains essayés, coût en places × composantes, réponse assurée)."""
        cout = 0
        for i, k in enumerate(grains, 1):
            bande = self.rng.permutation(np.flatnonzero(np.abs(self.theta) <= np.pi / k))
            moities = np.array_split(bande, 2)
            if not len(moities[1]):
                continue
            decalages = self.rng.uniform(0, k, 2) if k > 1 else (0.0, 0.0)
            un, deux = (self.ordre(x, y, c, k, d) for c, d in zip(moities, decalages))
            cout += len(bande) * (NB * self.m + 2 * MARGE) / k
            if un is not None and un == deux:
                return un, i, cout, True
        return 0.5, len(grains), cout, False


PAIRES = [(x, x + d) for d in range(1, NB) for x in range(NB - d)]


def essai(suite, grains):
    """Une ligne par paire, dans un sens tiré au hasard : juste, grains, coût, fausse certitude, distance."""
    lignes = []
    for x, y in PAIRES:
        a, b = (x, y) if suite.rng.random() < 0.5 else (y, x)
        r, g, cout, sure = suite.comparer(a, b, grains)
        juste = 0.5 if r == 0.5 else float(r == float(a < b))
        lignes.append((juste, g, cout, sure and juste == 0.0, y - x))
    return np.array(lignes, float)


def monde(n, m, graine):
    suite = Suite(n, m, np.random.default_rng(graine))
    res = {}
    for nom, grains in (("deux", GRAINS), ("fin", (1,)), ("fin5", (1,) * len(GRAINS)), *((f"urgence{j}", GRAINS[:j]) for j in (1, 2, 3))):
        L = essai(suite, grains)
        d = L[:, 4]
        proches, loin = d <= 2, d >= 4
        res[nom] = (L[:, 0].mean(), L[:, 3].mean(), L[:, 2].mean(), L[proches, 0].mean(), L[loin, 0].mean(),
                    L[proches, 1].mean(), L[loin, 1].mean())
    return res


def mesurer(reglage, mondes=MONDES):
    n, m = reglage
    R = [monde(n, m, [GRAINE, 51, g]) for g in range(mondes)]
    tirages = np.random.default_rng(0).integers(0, mondes, (2000, mondes))
    res = {"n": n, "m": m}
    for nom in R[0]:
        A = np.array([r[nom] for r in R])
        res[nom] = dict(zip(("juste", "fausse", "cout", "proches", "loin", "grains_proches", "grains_loin"),
                            A.mean(axis=0).tolist()))
    diff = np.array([r["deux"][5] - r["deux"][6] for r in R])
    res["gain_grains"], res["gain_grains_bas"] = float(diff.mean()), float(np.percentile(diff[tirages].mean(axis=1), 2.5))
    return res


def admis(r):
    deux, fin = r["deux"], r["fin5"]                         # témoin à nombre d’essais égal
    return (deux["juste"] > 0.9 and deux["juste"] >= fin["juste"] - 0.02 and deux["cout"] < fin["cout"]
            and deux["fausse"] < 0.05 and r["gain_grains_bas"] > 0)


def main():
    res = []
    with Pool(10) as groupe:
        for r in groupe.imap(mesurer, [(n, m) for n in DIMS for m in BATTEMENTS]):
            res.append(r)
            OUT.write_text(json.dumps({"mondes": MONDES, "graine": GRAINE, "resultats": res}, indent=1))
            d, f = r["deux"], r["fin"]
            print(f"n {r['n']:3d} m {r['m']}  deux {d['juste']:.2f} fausse {d['fausse']:.2f} coût {d['cout']:7.0f} "
                  f"grains {d['grains_proches']:.1f}/{d['grains_loin']:.1f}  |  fin {f['juste']:.2f} fausse "
                  f"{f['fausse']:.2f} coût {f['cout']:7.0f}  |  fin×5 {r['fin5']['juste']:.2f} fausse {r['fin5']['fausse']:.2f} "
                  f"coût {r['fin5']['cout']:7.0f}  |  gros seul proches/loin "
                  f"{r['urgence1']['proches']:.2f}/{r['urgence1']['loin']:.2f}{'  ADMIS' if admis(r) else ''}", flush=True)


if __name__ == "__main__":
    main()
