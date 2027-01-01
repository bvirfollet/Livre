"""E5 par couture de fragments (Journal §32.3). Exploratoire, graines jetables.

Éléments et suites : vecteurs de n phases. Une suite est s = Σ r^p ⊙ x (r = e^{iθ}, θ_j uniforme dans [−w, w]) : l'élément
x y occupe la place p. Chaque paire vécue (u, v) est cousue en ligne : on cherche u et v dans les suites connues en
tournant la suite ; les fragments qui partagent un élément sont réunis. « x précède y ? » compare les places des
occurrences les plus proches.

Approximations numériques provisoires : recherche sur toutes les suites et sur une grille de places.
Choix posés : présence d'un élément si la résonance dépasse SEUIL ; adjacence si l'écart de places est à moins de 0,5 de 1.

Usage : OMP_NUM_THREADS=1 python scripts/couture_E5.py
"""
import json
from pathlib import Path

import numpy as np

SEUIL, PAS, PORTEE, REPETITIONS, TAILLE_MAX = 0.5, 0.25, 16, 5, 30
GRILLE = np.arange(-PORTEE, PORTEE + PAS, PAS)
MONDES, GRAINE = 200, 50000
DIMS, LARGEURS = (64, 128, 256, 1024), (0.15, 0.3, 0.6, 1.0, 2.0)
OUT = Path(__file__).resolve().parents[1] / "docs" / "results" / "couture_E5.json"


class Memoire:
    def __init__(self, n, w, nb_elements, rng):
        self.n = n
        self.theta = rng.uniform(-w, w, n)
        self.x = np.exp(1j * rng.uniform(-np.pi, np.pi, (nb_elements, n)))
        self.tours = np.exp(1j * np.outer(GRILLE, self.theta))          # r^p pour chaque place de la grille
        self.suites, self.tailles = [], []

    def tourner(self, p):
        return np.exp(1j * p * self.theta)

    def places(self, s, e):
        """Places où l'élément e résonne dans la suite s : maxima locaux du profil au-dessus du seuil."""
        profil = ((self.tours.conj() * self.x[e].conj()) @ s).real / self.n
        m = profil[1:-1]
        pics = np.nonzero((m > SEUIL) & (m >= profil[:-2]) & (m > profil[2:]))[0] + 1
        return GRILLE[pics]

    def poser(self, i, e, p):
        if self.tailles[i] < TAILLE_MAX:
            self.suites[i] = self.suites[i] + self.tourner(p) * self.x[e]
            self.tailles[i] += 1

    def nouvelle(self, u, v):
        self.suites.append(self.x[u] + self.tourner(1) * self.x[v])
        self.tailles.append(2)

    def coudre(self, u, v):
        """Une paire vécue « u puis v »."""
        ou_u = [(i, p) for i, s in enumerate(self.suites) for p in self.places(s, u)]
        ou_v = [(i, q) for i, s in enumerate(self.suites) for q in self.places(s, v)]
        ensemble = [(abs(q - p - 1), i, p, q) for i, p in ou_u for j, q in ou_v if i == j]
        if ensemble:
            ecart, i, p, _ = min(ensemble)
            if ecart > 0.5:                                             # seconde occurrence (cycle)
                self.poser(i, v, p + 1)
        elif ou_u and ou_v:                                             # deux fragments : on tourne le second
            (i, p), (j, q) = ou_u[0], ou_v[0]
            self.suites[i] = self.suites[i] + self.tourner(p + 1 - q) * self.suites[j]
            self.tailles[i] += self.tailles[j]
            del self.suites[j], self.tailles[j]
        elif ou_u:
            self.poser(ou_u[0][0], v, ou_u[0][1] + 1)
        elif ou_v:
            self.poser(ou_v[0][0], u, ou_v[0][1] - 1)
        else:
            self.nouvelle(u, v)

    def precede(self, x, y):
        """1 : x avant y ; 0 : après ; 0,5 : pas de préférence."""
        ecarts = [q - p for s in self.suites for p in self.places(s, x) for q in self.places(s, y)]
        if not ecarts:
            return 0.5
        d = min(ecarts, key=abs)
        return 0.5 if d == 0 else float(d > 0)


def vivre(memoire, paires, rng):
    for k in rng.permutation(np.repeat(np.arange(len(paires)), REPETITIONS)):
        memoire.coudre(*paires[k])
    return memoire


def monde(n, w, graine):
    rng = np.random.default_rng(graine)
    chaine = vivre(Memoire(n, w, 7, rng), [(i, i + 1) for i in range(6)], rng)
    justes = {d: [chaine.precede(x, x + d) for x in range(1, 6 - d)] for d in (2, 3, 4)}
    cycle = vivre(Memoire(n, w, 3, rng), [(0, 1), (1, 2), (2, 0)], rng)
    c = [cycle.precede(x, y) for x, y in ((0, 1), (1, 2), (2, 0))]
    deux = vivre(Memoire(n, w, 8, rng), [(0, 1), (1, 2), (2, 3), (4, 5), (5, 6), (6, 7)], rng)
    sans_lien = [deux.precede(x, y) != 0.5 for x in range(4) for y in range(4, 8)]
    return {"d2": np.mean(justes[2]), "d34": np.mean(justes[3] + justes[4]),
            "bd": chaine.precede(1, 3), "cycle": np.mean(c), "cycle_entier": float(all(v == 1 for v in c)),
            "sans_lien": np.mean(sans_lien), "fragments": len(chaine.suites), "places": sum(chaine.tailles)}


def mesurer(n, w, mondes=MONDES):
    R = [monde(n, w, [GRAINE, g]) for g in range(mondes)]
    A = {k: np.array([r[k] for r in R], float) for k in R[0]}
    diff = A["d34"] - A["d2"]
    tirages = np.random.default_rng(0).integers(0, mondes, (2000, mondes))
    return {"n": n, "w": w, **{k: float(v.mean()) for k, v in A.items()},
            "diff": float(diff.mean()), "diff_bas": float(np.percentile(diff[tirages].mean(axis=1), 2.5))}


def main():
    res = []
    for n in DIMS:
        for w in LARGEURS:
            r = mesurer(n, w)
            res.append(r)
            OUT.write_text(json.dumps({"seuil": SEUIL, "mondes": MONDES, "graine": GRAINE,
                                       "repetitions": REPETITIONS, "resultats": res}, indent=1))
            print(f"n {n:5d} w {w:4.2f}  b<d {r['bd']:.2f}  d2 {r['d2']:.2f}  d3-4 {r['d34']:.2f}  diff {r['diff']:+.3f} "
                  f"[{r['diff_bas']:+.3f}]  cycle {r['cycle']:.2f} (entier {r['cycle_entier']:.2f})  sans lien "
                  f"{r['sans_lien']:.2f}  fragments {r['fragments']:.1f} places {r['places']:.1f}", flush=True)


if __name__ == "__main__":
    main()
