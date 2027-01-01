"""E5 sur la couture : reprise par l'autre occurrence, et urgence (grains limités). Journal §55. Exploratoire.

Approximations numériques provisoires : recherche sur toutes les traces, suites et éléments, grille de places.
Reprenable : les réglages déjà écrits dans le fichier de résultats sont sautés.

Usage : OMP_NUM_THREADS=1 python scripts/couture_E5_urgence.py
"""
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import couture_E5 as c
import couture_E5_contexte as k
import couture_E5_grains as e

URGENCES = (1, 2, 3, 5)
OUT = Path(__file__).resolve().parents[1] / "docs" / "results" / "couture_E5_urgence.json"


class Memoire(e.Memoire):
    def reprise(self, i, depart, grille, tours, bande):
        lus = []
        for x in range(len(self.x)):
            t = self.reconnues(x)
            if len(t):
                lus.append(self.lire_places(t, i, grille, tours, bande))
        bout = max((p.max() for p in lus if len(p)), default=None)
        derniers = [p for p in lus if len(p) and p.max() == bout]
        if len(derniers) != 1 or derniers[0].min() >= depart:      # rien de distinct, ou pas d'occurrence plus tôt
            return None
        return derniers[0].min()


def questions(memoire, liste, grains):
    """Par question (x juste en premier) : grains essayés, réponse (None → sans préférence), coût cumulé par grain."""
    lignes = []
    for ctx, x, y in liste:
        r, n_grains, cout = memoire.comparer(ctx, x, y, grains)
        lignes.append((n_grains, -1.0 if r is None else r, cout))
    return np.array(lignes, float)


def sous_urgence(L, j):
    """(juste, fausse certitude) quand seuls les j premiers grains sont permis."""
    connu = (L[:, 0] <= j) & (L[:, 1] >= 0)
    juste = np.where(connu, L[:, 1], 0.5)
    return juste, connu & (L[:, 1] == 0)


def monde(n, m, rho, graine):
    rng = np.random.default_rng(graine)
    vivre = lambda paires, nb: c.vivre(Memoire(n, m, nb, rng, rho), paires, rng)
    chaine, quatre, deux = vivre(k.CHAINE, 9), vivre(k.CYCLE4, 4), vivre(k.DEUX, 8)
    res = {}
    for nom, grains in e.MODES:
        q = {d: questions(chaine, [(0, x, x + d) for x in range(2, 8 - d)], grains) for d in (2, 3, 4)}
        loin = np.vstack([q[3], q[4]])
        quat = questions(quatre, [(i, (i + 2) % 4, (i + 3) % 4) for i in range(4)], grains)
        etr = questions(deux, [(0, x, y) for x in range(4, 8) for y in range(4, 8) if x != y], grains)
        tout = np.vstack([q[2], loin, quat])
        for j in URGENCES:
            res[nom, j] = (sous_urgence(q[2], j)[0].mean(), sous_urgence(loin, j)[0].mean(),
                           sous_urgence(quat, j)[0].mean(), sous_urgence(tout, j)[0].mean(),
                           sous_urgence(tout, j)[1].mean(), sous_urgence(quat, j)[1].mean(),
                           (sous_urgence(etr, j)[0] != 0.5).mean())
        res[nom, "cout"], res[nom, "grains"] = tout[:, 2].mean(), (q[2][:, 0].mean(), loin[:, 0].mean())
    return res


CLES = ("d2", "d34", "cycle4", "juste", "fausse", "fausse4", "sans_lien")


def mesurer(reglage, mondes=c.MONDES):
    n, m, rho = reglage
    R = [monde(n, m, rho, [c.GRAINE, 55, w]) for w in range(mondes)]
    tirages = np.random.default_rng(0).integers(0, mondes, (2000, mondes))
    bas = lambda d: float(np.percentile(d[tirages].mean(axis=1), 2.5))
    res = {"n": n, "m": m, "rho": rho}
    for nom, _ in e.MODES:
        res[nom] = {"cout": float(np.mean([r[nom, "cout"] for r in R]))}
        for j in URGENCES:
            A = np.array([r[nom, j] for r in R])
            res[nom][str(j)] = dict(zip(CLES, A.mean(axis=0).tolist()))
            res[nom][str(j)]["distance_bas"] = bas(A[:, 1] - A[:, 0])
    g = np.array([r["deux", "grains"] for r in R])
    res["gain_grains_bas"] = bas(g[:, 0] - g[:, 1])
    return res


def main():
    res = json.loads(OUT.read_text())["resultats"] if OUT.exists() else []
    faits = {(r["n"], r["m"], r["rho"]) for r in res}
    reste = [(n, m, rho) for n in e.DIMS for m in e.BATTEMENTS for rho in e.PARTS if (n, m, rho) not in faits]
    total = len(res) + len(reste)
    with Pool(10) as groupe:
        for r in groupe.imap_unordered(mesurer, reste):
            res.append(r)
            res.sort(key=lambda r: (r["n"], r["m"], r["rho"]))
            OUT.write_text(json.dumps({"mondes": c.MONDES, "graine": c.GRAINE, "resultats": res}, indent=1))
            d = r["deux"]
            print(f"[{len(res)}/{total}] n {r['n']} m {r['m']} rho {r['rho']} | cycle4 {d['5']['cycle4']:.3f} juste "
                  f"{d['5']['juste']:.2f} | urgence j=1,2,3 proches/loin "
                  + " ".join(f"{d[j]['d2']:.2f}/{d[j]['d34']:.2f}" for j in "123")
                  + " fausse " + " ".join(f"{d[j]['fausse']:.3f}" for j in "123"), flush=True)


if __name__ == "__main__":
    main()
