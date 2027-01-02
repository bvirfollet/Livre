"""Suite plate à plusieurs vitesses contre arbre de suites de quatre, même lecteur (Journal §68). Exploratoire.

Approximations numériques provisoires : recherche du maximum sur une grille de places couvrant la suite.

Usage : OMP_NUM_THREADS=1 python scripts/deux_solutions_distance.py
"""
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import comparaison_deux_grains as g
from rappel_imbrique import Suites

DIMS, BATTEMENTS, MONDES, GRAINE, URGENCES = (64, 128, 256), (1, 2, 4), 500, 68000, (1, 2, 3, 5)
OUT = Path(__file__).resolve().parents[1] / "docs" / "results" / "deux_solutions_distance.json"


class Suite(g.Suite):
    def __init__(self, longueur, n, m, rng):
        self.n, self.m, self.rng, self.longueur = n, m, rng, longueur
        self.theta = g.RAPIDE * 2.0 ** -rng.uniform(0, g.OCTAVES, n) * rng.choice((-1, 1), n)
        x = np.exp(1j * rng.uniform(-np.pi, np.pi, (longueur, n)))
        places = np.arange(longueur * m)
        self.accord = x.conj() * (np.exp(1j * np.outer(places, self.theta)) * x[places // m]).sum(axis=0)

    def ordre(self, x, y, composantes, k, decalage):
        grille = np.arange(-g.MARGE + decalage, self.longueur * self.m + g.MARGE, k)
        profils = (np.exp(-1j * np.outer(grille, self.theta[composantes])) @ self.accord[[x, y]][:, composantes].T).real
        px, py = grille[profils.argmax(axis=0)]
        return None if px == py else float(px < py)


def plate(longueur, n, m, rng):
    s = Suite(longueur, n, m, rng)

    def repondre(x, y):
        r, grains, _, sure = s.comparer(x, y, g.GRAINS)
        return (float(r == float(x < y)) if sure else 0.5), grains, sure, 0

    return repondre, 1


def arbre(longueur, n, m, rng, ordre_tire):
    a = Suites()
    liens = rng.permutation(longueur - 1) if ordre_tire else range(longueur - 1)
    for i in liens:
        a.vivre(int(i), int(i) + 1)

    def premier_element(membre):
        return min(premier_element(c) for c in a.membres[membre]) if isinstance(membre, tuple) else membre

    suites = {s: (sorted(ms, key=premier_element), Suite(len(ms), n, m, rng)) for s, ms in a.membres.items()}

    def repondre(x, y):
        lx, ly = a.lignee(x), a.lignee(y)
        commun = next(s for s in lx[1:] if s in ly)
        cx, cy = lx[lx.index(commun) - 1], ly[ly.index(commun) - 1]
        membres, suite = suites[commun]
        i, j = membres.index(cx), membres.index(cy)
        r, grains, _, sure = suite.comparer(i, j, g.GRAINS)
        acces = lx.index(commun) - 1                                # niveaux à monter
        return (float(r == float(i < j)) if sure else 0.5), grains, sure, acces

    return repondre, len(suites)


def lire(repondre, paires, rng):
    """(juste, grains, assurée, accès) par paire, posée dans un sens tiré au hasard."""
    return np.array([repondre(*((x, y) if rng.random() < 0.5 else (y, x))) for x, y in paires], float)


def sous_urgence(L, j, facture):
    connu = (L[:, 2] > 0) & (L[:, 1] + facture * L[:, 3] <= j)
    return float(np.where(connu, L[:, 0], 0.5).mean())


SEPT = {"d2": [(1, 3), (2, 4), (3, 5)], "d34": [(1, 4), (2, 5), (1, 5)]}
SEIZE = {"meme3": [(b, b + 3) for b in (0, 4, 8, 12)],                       # même suite, d = 3
         "voisines4": [(x, x + 4) for x in range(12)]}                        # suites voisines, d = 4


def monde(n, m, w):
    rng = np.random.default_rng([GRAINE, n, m, w])
    res = {}
    for longueur, groupes in ((7, SEPT), (16, SEIZE)):
        solutions = {"B": arbre(longueur, n, m, rng, False), "A": plate(longueur, n, m, rng)}
        solutions["A_egal"] = plate(longueur, n * solutions["B"][1], m, rng)
        if longueur == 7:
            solutions["B_forme"] = arbre(longueur, n, m, rng, True)
        for nom, (repondre, _) in solutions.items():
            for groupe, paires in groupes.items():
                res[nom, groupe] = lire(repondre, paires, rng)
    return res


def mesurer(reglage):
    n, m = reglage
    R = [monde(n, m, w) for w in range(MONDES)]
    tirages = np.random.default_rng(0).integers(0, MONDES, (2000, MONDES))
    res = {"n": n, "m": m}
    for nom in ("A", "A_egal", "B", "B_forme"):
        r = res[nom] = {}
        for facture in (0, 1):
            for j in URGENCES:
                cles = [("distance", "d34", "d2")] + ([("contraste", "voisines4", "meme3")] if nom != "B_forme" else [])
                for cle, a, b in cles:
                    va = np.array([sous_urgence(w[nom, a], j, facture) for w in R])
                    vb = np.array([sous_urgence(w[nom, b], j, facture) for w in R])
                    r[f"{cle}_j{j}_f{facture}"] = {"a": float(va.mean()), "b": float(vb.mean()),
                                                   "bas": float(np.percentile((va - vb)[tirages].mean(1), 2.5)),
                                                   "haut": float(np.percentile((va - vb)[tirages].mean(1), 97.5))}
        r["juste_libre"] = float(np.mean([np.concatenate([w[nom, "d2"], w[nom, "d34"]])[:, 0].mean() for w in R]))
        r["grains_d2"], r["grains_d34"] = (float(np.mean([w[nom, k][:, 1].mean() for w in R])) for k in ("d2", "d34"))
        if nom != "B_forme":
            r["grains_meme3"], r["grains_voisines4"] = (float(np.mean([w[nom, k][:, 1].mean() for w in R]))
                                                        for k in ("meme3", "voisines4"))
    return res


def main():
    res = []
    reglages = [(n, m) for n in DIMS for m in BATTEMENTS]
    with Pool(10) as groupe:
        for r in groupe.imap(mesurer, reglages):
            res.append(r)
            OUT.write_text(json.dumps({"mondes": MONDES, "graine": GRAINE, "resultats": res}, indent=1))
            print(f"[{len(res)}/{len(reglages)}] n {r['n']} m {r['m']} | " + " | ".join(
                f"{nom} libre {r[nom]['juste_libre']:.2f} dist "
                + " ".join(f"{r[nom][f'distance_j{j}_f0']['a'] - r[nom][f'distance_j{j}_f0']['b']:+.3f}" for j in (1, 2, 3))
                for nom in ("A", "A_egal", "B", "B_forme")), flush=True)


if __name__ == "__main__":
    main()
