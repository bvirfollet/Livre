"""E5 par couture, question située : « depuis c, x ou y d'abord ? » (Journal §36). Exploratoire, graines jetables.

Même mémoire pour deux sortes de traces : les paires vécues, gardées telles quelles (poids fort), et les suites cousues
(symboles, poids faible). Une paire vécue qui part du contexte répond d'abord ; sinon on lit la suite cousue en avançant
depuis le contexte. La couture teste l'ordre (et non le voisinage) ; une paire qui contredit une suite y ajoute une
seconde occurrence (« x y z x », §35.1). Chaîne de 9 : les éléments demandés ne sont jamais voisins du contexte.

Approximations numériques provisoires : recherche sur toutes les suites et sur une grille de places.

Usage : OMP_NUM_THREADS=1 python scripts/couture_E5_contexte.py
"""
import json
from pathlib import Path

import numpy as np

import couture_E5 as c

CHAINE = [(i, i + 1) for i in range(8)]
CYCLE = [(0, 1), (1, 2), (2, 0)]
CYCLE4 = [(0, 1), (1, 2), (2, 3), (3, 0)]
DEUX = [(0, 1), (1, 2), (2, 3), (4, 5), (5, 6), (6, 7)]
OUT = Path(__file__).resolve().parents[1] / "docs" / "results" / "couture_E5_contexte.json"


class Memoire(c.Memoire):
    def __init__(self, n, w, nb_elements, rng):
        super().__init__(n, w, nb_elements, rng)
        self.vecues = set()

    def coudre(self, u, v):
        self.vecues.add((u, v))
        ou_u = [(i, p) for i, s in enumerate(self.suites) for p in self.places(s, u)]
        ou_v = [(i, q) for i, s in enumerate(self.suites) for q in self.places(s, v)]
        ensemble = [(i, p, q) for i, p in ou_u for j, q in ou_v if i == j]
        if ensemble:
            if not any(q > p for _, p, q in ensemble):               # l'ordre vécu contredit la suite
                i, p, _ = ensemble[0]
                self.poser(i, v, p + 1)
        else:
            super().coudre(u, v)

    def depuis(self, ctx, x, y):
        """1 : x rencontré avant y en partant de ctx ; 0 : y d'abord ; 0,5 : pas de préférence."""
        if (ctx, x) in self.vecues or (ctx, y) in self.vecues:
            return 0.5 if (ctx, x) in self.vecues and (ctx, y) in self.vecues else float((ctx, x) in self.vecues)
        vus = set()
        while ctx is not None and ctx not in vus:
            vus.add(ctx)
            r = self.lire(ctx, x, y)
            if r is not None:
                return r
            ctx = next((v for u, v in sorted(self.vecues) if u == ctx), None)   # rien devant : un pas vécu, puis relire
        return 0.5

    def lire(self, ctx, x, y):
        for s in sorted(range(len(self.suites)), key=lambda i: -self.tailles[i]):
            depart = self.places(self.suites[s], ctx)
            if not len(depart):
                continue
            devant = [[q - depart[0] for q in self.places(self.suites[s], e) if q > depart[0]] for e in (x, y)]
            if not devant[0] and not devant[1]:
                continue
            dx, dy = (min(d) if d else np.inf for d in devant)
            return 0.5 if dx == dy else float(dx < dy)
        return None


def monde(n, w, graine):
    rng = np.random.default_rng(graine)
    chaine = c.vivre(Memoire(n, w, 9, rng), CHAINE, rng)
    justes = {d: [chaine.depuis(0, x, x + d) for x in range(2, 8 - d)] for d in (2, 3, 4)}
    cycle = c.vivre(Memoire(n, w, 3, rng), CYCLE, rng)
    tient = [cycle.depuis(a, b, e) for a, b, e in ((0, 1, 2), (1, 2, 0), (2, 0, 1))]
    quatre = c.vivre(Memoire(n, w, 4, rng), CYCLE4, rng)
    compose = [quatre.depuis(a, (a + 2) % 4, (a + 3) % 4) for a in range(4)]
    deux = c.vivre(Memoire(n, w, 8, rng), DEUX, rng)
    return {"d2": np.mean(justes[2]), "d34": np.mean(justes[3] + justes[4]), "cycle": np.mean(tient), "cycle4": np.mean(compose),
            "sans_lien": np.mean([deux.depuis(0, x, y) != 0.5 for x in range(4, 8) for y in range(4, 8) if x != y]),
            "fragments": len(chaine.suites), "places": sum(chaine.tailles)}


def mesurer(n, w, mondes=c.MONDES):
    R = [monde(n, w, [c.GRAINE, 36, g]) for g in range(mondes)]
    A = {k: np.array([r[k] for r in R], float) for k in R[0]}
    diff = A["d34"] - A["d2"]
    tirages = np.random.default_rng(0).integers(0, mondes, (2000, mondes))
    return {"n": n, "w": w, **{k: float(v.mean()) for k, v in A.items()},
            "diff": float(diff.mean()), "diff_bas": float(np.percentile(diff[tirages].mean(axis=1), 2.5))}


def main():
    res = []
    for n in c.DIMS:
        for w in c.LARGEURS:
            r = mesurer(n, w)
            res.append(r)
            OUT.write_text(json.dumps({"seuil": c.SEUIL, "mondes": c.MONDES, "graine": c.GRAINE,
                                       "repetitions": c.REPETITIONS, "resultats": res}, indent=1))
            print(f"n {n:5d} w {w:4.2f}  d2 {r['d2']:.2f}  d3-4 {r['d34']:.2f}  diff {r['diff']:+.3f} "
                  f"[{r['diff_bas']:+.3f}]  cycle {r['cycle']:.2f}  cycle4 composé {r['cycle4']:.2f}  sans lien {r['sans_lien']:.2f}  "
                  f"fragments {r['fragments']:.1f} places {r['places']:.1f}", flush=True)


if __name__ == "__main__":
    main()
