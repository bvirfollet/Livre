"""E5 avec un nombre de pas réglé par K_ana (Journal §44). Exploratoire.

Mémoire et couture du §39. Répondre : deux coups d'œil (deux moitiés des composantes lentes, contexte pesé par 1 − K) ;
s'ils ne s'accordent pas, on déroule au plus N = (1 − K)·N0 paires vécues.

Approximations numériques provisoires : paires vécues exactes ; recherche sur toutes les traces, suites et places.

Usage : OMP_NUM_THREADS=1 python scripts/couture_E5_pas.py
"""
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import couture_E5 as c
import couture_E5_attention as a
import couture_E5_contexte as k
import couture_E5_souvenirs as s

N0, NIVEAUX, DIMS, LENTS, PARTS = 8, (0.0, 0.25, 0.5, 0.75, 1.0), (1024, 2048), (0.15, 0.3, 0.6), (0.25, 0.5)
OUT = Path(__file__).resolve().parents[1] / "docs" / "results" / "couture_E5_pas.json"


class Memoire(a.Memoire):
    def __init__(self, n, w, nb_elements, rng, rho, K=0.0):
        super().__init__(n, w, nb_elements, rng, rho)
        self.K, self.lecture_K = K, 0.0

    def places(self, suite, e):
        if not self.traces:
            return s.GRILLE_VIDE
        t = np.array(self.traces)
        t = t[(t @ self.x[e].conj()).real / self.n > s.RECONNU]
        if not len(t):
            return s.GRILLE_VIDE
        K, r = self.lecture_K, self.rho
        if K:                                      # contexte pesé par 1 − K, résonance propre ramenée à 1
            propre = np.sqrt(r) * self.x[e]
            t = (propre + (1 - K) * (t - propre)) / (r + (1 - K) * (1 - r))
        b = self.bande
        profils = (self.tours[:, b].conj() @ (t[:, b].conj() * suite[b]).T).real / b.sum()
        return np.sort(c.GRILLE[profils.argmax(axis=0)[profils.max(axis=0) > c.SEUIL]])

    def coup_d_oeil(self, ctx, x, y):
        lentes = self.rng.permutation(np.flatnonzero(self.reponse))
        self.bande = np.zeros(self.n, bool)
        self.bande[lentes[: len(lentes) // 2]] = True
        self.lecture_K = self.K
        r = self.lire(ctx, x, y)
        self.bande, self.lecture_K = self.ecriture, 0.0
        return r

    def derouler(self, ctx, x, y, pas):
        """(réponse ou None, pas faits)."""
        for i in range(1, pas + 1):
            ctx = next((v for u, v in sorted(self.vecues) if u == ctx), None)
            if ctx in (x, y):
                return float(ctx == x), i
            if ctx is None:
                return None, i
        return None, pas

    def repondre(self, ctx, x, y):
        un, deux = self.coup_d_oeil(ctx, x, y), self.coup_d_oeil(ctx, x, y)
        self.accord = un == deux and un in (0.0, 1.0)
        if self.accord:
            return un, 0
        r, pas = self.derouler(ctx, x, y, round((1 - self.K) * N0))
        return (0.5 if r is None else r), pas


def trier(m, questions):
    """Par question : réponse, pas, accord des coups d'œil sur le faux (fausse certitude), accord sur le juste."""
    lignes = []
    for ctx, x, y in questions:
        r, pas = m.repondre(ctx, x, y)
        lignes.append((r, pas, m.accord and r == 0.0, m.accord and r == 1.0))
    return np.array(lignes, float)


def monde(n, w, rho, K, graine):
    rng = np.random.default_rng(graine)
    vivre = lambda paires, nb: c.vivre(Memoire(n, w, nb, rng, rho, K), paires, rng)
    chaine = vivre(k.CHAINE, 9)
    q = {d: trier(chaine, [(0, x, x + d) for x in range(2, 8 - d)]) for d in (2, 3, 4)}
    loin = np.vstack([q[3], q[4]])
    quatre = vivre(k.CYCLE4, 4)
    compose = trier(quatre, [(i, (i + 2) % 4, (i + 3) % 4) for i in range(4)])
    deux = vivre(k.DEUX, 8)
    return {"d2": q[2][:, 0].mean(), "d34": loin[:, 0].mean(), "pas2": q[2][:, 1].mean(), "pas34": loin[:, 1].mean(),
            "cycle4": compose[:, 0].mean(), "pas_cycle4": compose[:, 1].mean(),
            "fausse4": compose[:, 2].mean(), "sure4": compose[:, 3].mean(),
            "fausse2": q[2][:, 2].mean(), "fausse34": loin[:, 2].mean(),
            "sans_lien": np.mean([deux.repondre(0, x, y)[0] != 0.5 for x in range(4, 8) for y in range(4, 8) if x != y])}


def mesurer(reglage, mondes=c.MONDES):
    n, w, rho, K = reglage
    R = [monde(n, w, rho, K, [c.GRAINE, 44, g]) for g in range(mondes)]
    A = {cle: np.array([r[cle] for r in R], float) for cle in R[0]}
    tirages = np.random.default_rng(0).integers(0, mondes, (2000, mondes))
    res = {"n": n, "w": w, "rho": rho, "K": K, **{cle: float(v.mean()) for cle, v in A.items()}}
    for nom, diff in (("gain", A["d34"] - A["d2"]), ("gain_pas", A["pas2"] - A["pas34"])):
        res[nom] = float(diff.mean())
        res[nom + "_bas"] = float(np.percentile(diff[tirages].mean(axis=1), 2.5))
    return res


def admis(r):
    return r["cycle4"] > 0.9 and r["sans_lien"] < 0.05 and (r["gain_bas"] > 0 or r["gain_pas_bas"] > 0)


def main():
    res = json.loads(OUT.read_text())["resultats"] if OUT.exists() else []
    faits = {(r["n"], r["w"], r["rho"], r["K"]) for r in res}
    reste = [g for g in ((n, w, rho, K) for n in DIMS for w in LENTS for rho in PARTS for K in NIVEAUX)
             if g not in faits]
    total = len(res) + len(reste)
    with Pool(10) as groupe:
        for r in groupe.imap_unordered(mesurer, reste):
            res.append(r)
            res.sort(key=lambda r: (r["n"], r["w"], r["rho"], r["K"]))
            OUT.write_text(json.dumps({"N0": N0, "mondes": c.MONDES, "graine": c.GRAINE, "resultats": res}, indent=1))
            print(f"[{len(res)}/{total}] n {r['n']} w {r['w']} rho {r['rho']} K {r['K']}  d2 {r['d2']:.2f} d3-4 "
                  f"{r['d34']:.2f}  pas {r['pas2']:.1f}/{r['pas34']:.1f}  cycle4 {r['cycle4']:.2f} fausse {r['fausse4']:.2f}  sans lien "
                  f"{r['sans_lien']:.2f}{'  ADMIS' if admis(r) else ''}", flush=True)


if __name__ == "__main__":
    main()
