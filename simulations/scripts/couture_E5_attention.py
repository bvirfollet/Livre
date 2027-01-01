"""E5 : coudre avec les rangs rapides (attention), répondre avec les rangs lents (Journal §39). Exploratoire.

Même mémoire et mêmes traces qu'au §37 ; seule change la moitié des composantes que l'on lit.
Approximations numériques provisoires : recherche sur toutes les traces, toutes les suites et une grille de places.

Usage : OMP_NUM_THREADS=1 python scripts/couture_E5_attention.py
"""
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import couture_E5 as c
import couture_E5_contexte as k
import couture_E5_souvenirs as s

RAPIDE, LENTS, PARTS, DIMS = 2.0, (0.15, 0.3, 0.6), (0.25, 0.5, 1.0), (256, 1024, 2048)
OUT = Path(__file__).resolve().parents[1] / "docs" / "results" / "couture_E5_attention.json"


class Memoire(s.Memoire):
    def __init__(self, n, w, nb_elements, rng, rho):
        super().__init__(n, w, nb_elements, rng, rho)
        rapides = np.arange(n) < n // 2
        self.theta = np.where(rapides, rng.uniform(-RAPIDE, RAPIDE, n), rng.uniform(-w, w, n))
        self.tours = np.exp(1j * np.outer(c.GRILLE, self.theta))
        self.ecriture, self.reponse = rapides, ~rapides
        self.bande = self.ecriture

    def places(self, suite, e):
        if not self.traces:
            return s.GRILLE_VIDE
        t = np.array(self.traces)
        t = t[(t @ self.x[e].conj()).real / self.n > s.RECONNU]
        if not len(t):
            return s.GRILLE_VIDE
        b = self.bande
        profils = (self.tours[:, b].conj() @ (t[:, b].conj() * suite[b]).T).real / b.sum()
        return np.sort(c.GRILLE[profils.argmax(axis=0)[profils.max(axis=0) > c.SEUIL]])

    def depuis(self, ctx, x, y):
        self.bande = self.reponse
        r = super().depuis(ctx, x, y)
        self.bande = self.ecriture
        return r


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
    R = [monde(n, w, rho, [c.GRAINE, 39, g]) for g in range(mondes)]
    A = {cle: np.array([r[cle] for r in R], float) for cle in R[0]}
    diff = A["d34"] - A["d2"]
    tirages = np.random.default_rng(0).integers(0, mondes, (2000, mondes))
    return {"n": n, "w": w, "rho": rho, **{cle: float(v.mean()) for cle, v in A.items()},
            "diff": float(diff.mean()), "diff_bas": float(np.percentile(diff[tirages].mean(axis=1), 2.5))}


def main():
    res = json.loads(OUT.read_text())["resultats"] if OUT.exists() else []
    faits = {(r["n"], r["w"], r["rho"]) for r in res}
    reste = [(n, w, rho) for n in DIMS for w in LENTS for rho in PARTS if (n, w, rho) not in faits]
    total = len(res) + len(reste)
    with Pool(10) as groupe:
        for r in groupe.imap_unordered(mesurer, reste):
            res.append(r)
            res.sort(key=lambda r: (r["n"], r["w"], r["rho"]))
            OUT.write_text(json.dumps({"rapide": RAPIDE, "reconnu": s.RECONNU, "mondes": c.MONDES,
                                       "graine": c.GRAINE, "resultats": res}, indent=1))
            print(f"[{len(res)}/{total}] n {r['n']:5d} w {r['w']:4.2f} rho {r['rho']:4.2f}  diff {r['diff']:+.3f} "
                  f"[{r['diff_bas']:+.3f}]  d2 {r['d2']:.2f}  cycle4 {r['cycle4']:.2f}  sans lien {r['sans_lien']:.2f}  "
                  f"places {r['places']:.1f}{'  ADMIS' if s.admis(r) else ''}", flush=True)


if __name__ == "__main__":
    main()
