"""E5 par couture, chaque occurrence gardée comme souvenir séparé avec son contexte (Journal §37). Exploratoire.

Une place posée garde sa trace : contenu √ρ·x + √(1−ρ)·c (c : contexte de l'instant). Interrogé par x, on retrouve les
traces qui lui ressemblent, puis chacune est située par son contenu entier, à son seul meilleur rang. Couture, lecture
et monde : ceux du §36.

Approximations numériques provisoires : recherche sur toutes les traces, toutes les suites et une grille de places.
Reprenable : les réglages déjà écrits dans le fichier de résultats sont sautés.

Usage : OMP_NUM_THREADS=1 python scripts/couture_E5_souvenirs.py
"""
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import couture_E5 as c
import couture_E5_contexte as k

RECONNU, PARTS, DIMS = 0.3, (0.1, 0.25, 0.5, 0.75, 1.0), (128, 256, 1024)
OUT = Path(__file__).resolve().parents[1] / "docs" / "results" / "couture_E5_souvenirs.json"


class Memoire(k.Memoire):
    def __init__(self, n, w, nb_elements, rng, rho):
        super().__init__(n, w, nb_elements, rng)
        self.rho, self.rng, self.traces = rho, rng, []

    def trace(self, e):
        contexte = np.exp(1j * self.rng.uniform(-np.pi, np.pi, self.n))
        self.traces.append(np.sqrt(self.rho) * self.x[e] + np.sqrt(1 - self.rho) * contexte)
        return self.traces[-1]

    def places(self, s, e):
        if not self.traces:
            return GRILLE_VIDE
        t = np.array(self.traces)
        t = t[(t @ self.x[e].conj()).real / self.n > RECONNU]
        if not len(t):
            return GRILLE_VIDE
        profils = (self.tours.conj() @ (t.conj() * s).T).real / self.n
        meilleur = profils.argmax(axis=0)
        return np.sort(c.GRILLE[meilleur[profils.max(axis=0) > c.SEUIL]])

    def poser(self, i, e, p):
        if self.tailles[i] < c.TAILLE_MAX:
            self.suites[i] = self.suites[i] + self.tourner(p) * self.trace(e)
            self.tailles[i] += 1

    def nouvelle(self, u, v):
        self.suites.append(self.trace(u) + self.tourner(1) * self.trace(v))
        self.tailles.append(2)


GRILLE_VIDE = c.GRILLE[:0]


def monde(n, w, rho, graine):
    rng = np.random.default_rng(graine)
    vivre = lambda paires, nb: c.vivre(Memoire(n, w, nb, rng, rho), paires, rng)
    chaine = vivre(k.CHAINE, 9)
    justes = {d: [chaine.depuis(0, x, x + d) for x in range(2, 8 - d)] for d in (2, 3, 4)}
    cycle = vivre(k.CYCLE, 3)
    tient = [cycle.depuis(a, b, e) for a, b, e in ((0, 1, 2), (1, 2, 0), (2, 0, 1))]
    quatre = vivre(k.CYCLE4, 4)
    compose = [quatre.depuis(a, (a + 2) % 4, (a + 3) % 4) for a in range(4)]
    deux = vivre(k.DEUX, 8)
    return {"d2": np.mean(justes[2]), "d34": np.mean(justes[3] + justes[4]), "cycle": np.mean(tient),
            "cycle4": np.mean(compose),
            "sans_lien": np.mean([deux.depuis(0, x, y) != 0.5 for x in range(4, 8) for y in range(4, 8) if x != y]),
            "fragments": len(chaine.suites), "places": sum(chaine.tailles)}


def mesurer(reglage, mondes=c.MONDES):
    n, w, rho = reglage
    R = [monde(n, w, rho, [c.GRAINE, 37, g]) for g in range(mondes)]
    A = {cle: np.array([r[cle] for r in R], float) for cle in R[0]}
    diff = A["d34"] - A["d2"]
    tirages = np.random.default_rng(0).integers(0, mondes, (2000, mondes))
    return {"n": n, "w": w, "rho": rho, **{cle: float(v.mean()) for cle, v in A.items()},
            "diff": float(diff.mean()), "diff_bas": float(np.percentile(diff[tirages].mean(axis=1), 2.5))}


def admis(r):
    return r["diff_bas"] > 0 and r["cycle4"] > 0.9 and r["sans_lien"] < 0.05


def main():
    res = json.loads(OUT.read_text())["resultats"] if OUT.exists() else []
    faits = {(r["n"], r["w"], r["rho"]) for r in res}
    reste = [(n, w, rho) for n in DIMS for w in c.LARGEURS for rho in PARTS if (n, w, rho) not in faits]
    total = len(res) + len(reste)
    with Pool(10) as groupe:
        for r in groupe.imap_unordered(mesurer, reste):
            res.append(r)
            res.sort(key=lambda r: (r["n"], r["w"], r["rho"]))
            OUT.write_text(json.dumps({"reconnu": RECONNU, "seuil": c.SEUIL, "mondes": c.MONDES, "graine": c.GRAINE,
                                       "resultats": res}, indent=1))
            print(f"[{len(res)}/{total}] n {r['n']:5d} w {r['w']:4.2f} rho {r['rho']:4.2f}  diff {r['diff']:+.3f} "
                  f"[{r['diff_bas']:+.3f}]  d2 {r['d2']:.2f}  cycle {r['cycle']:.2f}  cycle4 {r['cycle4']:.2f}  sans "
                  f"lien {r['sans_lien']:.2f}  places {r['places']:.1f}{'  ADMIS' if admis(r) else ''}", flush=True)


if __name__ == "__main__":
    main()
