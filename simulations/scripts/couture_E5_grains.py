"""E5 : suite cousue, comparée du gros grain au fin (Journal §53). Exploratoire.

Couture et traces du §39 ; une trace occupe m places (m battements). Approximations numériques provisoires : recherche sur
toutes les traces et suites, grille de places ; paires vécues exactes dans la seule variante « avec liste ».
Reprenable : les réglages déjà écrits dans le fichier de résultats sont sautés.

Usage : OMP_NUM_THREADS=1 python scripts/couture_E5_grains.py
"""
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import comparaison_deux_grains as g
import couture_E5 as c
import couture_E5_contexte as k
import couture_E5_souvenirs as s

DIMS, BATTEMENTS, PARTS, PAS_LISTE = (256, 512, 1024), (1, 2, 4), (0.25, 0.5), 8
MODES = (("deux", g.GRAINS), ("fin5", (1,) * len(g.GRAINS)))
OUT = Path(__file__).resolve().parents[1] / "docs" / "results" / "couture_E5_grains.json"


class Memoire(s.Memoire):
    def __init__(self, n, m, nb_elements, rng, rho):
        super().__init__(n, 1.0, nb_elements, rng, rho)
        self.m = m
        self.theta = g.RAPIDE * 2.0 ** -rng.uniform(0, g.OCTAVES, n) * rng.choice((-1, 1), n)
        self.bloc = np.exp(1j * np.outer(np.arange(m), self.theta)).sum(axis=0)       # les m places d'un événement
        self.tours = np.exp(1j * np.outer(c.GRILLE * m, self.theta))

    def tourner(self, p):                                  # p en événements : m places chacun
        return np.exp(1j * p * self.m * self.theta)

    def reconnues(self, e):
        if not self.traces:
            return np.empty((0, self.n), complex)
        t = np.array(self.traces)
        return t[(t @ self.x[e].conj()).real / self.n > s.RECONNU] * self.bloc

    def reperer(self, suite, t, tours, bande):
        """Place de chaque trace (indice dans la grille), si sa résonance dépasse le seuil."""
        norme = (np.abs(self.bloc[bande]) ** 2).sum()
        profils = (tours[:, bande].conj() @ (t[:, bande].conj() * suite[bande]).T).real / norme
        return profils.argmax(axis=0)[profils.max(axis=0) > c.SEUIL]

    def places(self, suite, e):                            # pour coudre : toutes les composantes, en événements
        t = self.reconnues(e)
        if not len(t):
            return s.GRILLE_VIDE
        return np.sort(c.GRILLE[self.reperer(suite, t, self.tours, np.ones(self.n, bool))])

    def poser(self, i, e, p):
        if self.tailles[i] < c.TAILLE_MAX:
            self.suites[i] = self.suites[i] + self.tourner(p) * self.bloc * self.trace(e)
            self.tailles[i] += 1

    def nouvelle(self, u, v):
        self.suites.append(self.bloc * (self.trace(u) + self.tourner(1) * self.trace(v)))
        self.tailles.append(2)

    def coup_d_oeil(self, ctx, x, y, bande, pas, decalage):
        """1 : x rencontré avant y depuis ctx ; 0 : y d'abord ; None : rien de départagé."""
        grille = np.arange(c.GRILLE[0] * self.m + decalage, c.GRILLE[-1] * self.m, pas)
        tours = np.exp(1j * np.outer(grille, self.theta[bande]))
        traces = [self.reconnues(e) for e in (ctx, x, y)]
        if not all(len(t) for t in traces):
            return None
        for i in sorted(range(len(self.suites)), key=lambda i: -self.tailles[i]):
            lues = [self.lire_places(t, i, grille, tours, bande) for t in traces]
            if not len(lues[0]):
                continue
            depart = lues[0].min()
            while depart is not None:
                if depart in lues[1] or depart in lues[2]:    # même case que le contexte : à affiner
                    return None
                dx, dy = (min((q - depart for q in places if q > depart), default=np.inf) for places in lues[1:])
                if dx != dy:
                    return float(dx < dy)
                depart = self.reprise(i, depart, grille, tours, bande) if dx == np.inf else None
        return None

    def lire_places(self, traces, i, grille, tours, bande):
        norme = (np.abs(self.bloc[bande]) ** 2).sum()
        profils = (tours.conj() @ (traces[:, bande].conj() * self.suites[i][bande]).T).real / norme
        return grille[profils.argmax(axis=0)[profils.max(axis=0) > c.SEUIL]]

    def reprise(self, i, depart, grille, tours, bande):
        """Nouveau point de départ quand rien n'est devant ; aucun ici (voir couture_E5_urgence)."""
        return None

    def comparer(self, ctx, x, y, grains):
        """(réponse ou None, grains essayés, coût en places × composantes)."""
        cout = 0.0
        for i, pas in enumerate(grains, 1):
            bande = self.rng.permutation(np.flatnonzero(np.abs(self.theta) <= np.pi / pas))
            moities = np.array_split(bande, 2)
            decalages = self.rng.uniform(0, pas, 2) if pas > 1 else (0.0, 0.0)
            un, deux = (self.coup_d_oeil(ctx, x, y, b, pas, d) for b, d in zip(moities, decalages))
            cout += len(bande) * (c.GRILLE[-1] - c.GRILLE[0]) * self.m / pas
            if un is not None and un == deux:
                return un, i, cout
        return None, len(grains), cout

    def derouler(self, ctx, x, y):
        for _ in range(PAS_LISTE):
            ctx = next((v for u, v in sorted(self.vecues) if u == ctx), None)
            if ctx is None or ctx in (x, y):
                return 0.5 if ctx is None else float(ctx == x)
        return 0.5


def questions(memoire, liste, grains):
    """Par question (ctx, x, y), x juste en premier : sans liste, avec liste, fausse certitude, grains, coût."""
    lignes = []
    for ctx, x, y in liste:
        r, n_grains, cout = memoire.comparer(ctx, x, y, grains)
        lignes.append((0.5 if r is None else r, memoire.derouler(ctx, x, y) if r is None else r, r == 0.0, n_grains, cout))
    return np.array(lignes, float)


def monde(n, m, rho, graine):
    rng = np.random.default_rng(graine)
    vivre = lambda paires, nb: c.vivre(Memoire(n, m, nb, rng, rho), paires, rng)
    chaine, quatre, deux = vivre(k.CHAINE, 9), vivre(k.CYCLE4, 4), vivre(k.DEUX, 8)
    res = {"places": sum(chaine.tailles)}
    for nom, grains in MODES:
        q = {d: questions(chaine, [(0, x, x + d) for x in range(2, 8 - d)], grains) for d in (2, 3, 4)}
        loin = np.vstack([q[3], q[4]])
        quat = questions(quatre, [(i, (i + 2) % 4, (i + 3) % 4) for i in range(4)], grains)
        etr = questions(deux, [(0, x, y) for x in range(4, 8) for y in range(4, 8) if x != y], grains)
        tout = np.vstack([q[2], loin, quat])
        res[nom] = {"d2": q[2][:, 0].mean(), "d34": loin[:, 0].mean(), "cycle4": quat[:, 0].mean(),
                    "cycle4_liste": quat[:, 1].mean(), "juste": tout[:, 0].mean(), "juste_liste": tout[:, 1].mean(),
                    "fausse": tout[:, 2].mean(), "fausse4": quat[:, 2].mean(), "cout": tout[:, 4].mean(),
                    "grains2": q[2][:, 3].mean(), "grains34": loin[:, 3].mean(), "sans_lien": (etr[:, 0] != 0.5).mean()}
    return res


def mesurer(reglage, mondes=c.MONDES):
    n, m, rho = reglage
    R = [monde(n, m, rho, [c.GRAINE, 53, j]) for j in range(mondes)]
    res = {"n": n, "m": m, "rho": rho, "places": float(np.mean([r["places"] for r in R]))}
    for nom, _ in MODES:
        res[nom] = {cle: float(np.mean([r[nom][cle] for r in R])) for cle in R[0][nom]}
    diff = np.array([r["deux"]["grains2"] - r["deux"]["grains34"] for r in R])
    tirages = np.random.default_rng(0).integers(0, mondes, (2000, mondes))
    res["gain_grains"], res["gain_grains_bas"] = float(diff.mean()), float(np.percentile(diff[tirages].mean(axis=1), 2.5))
    return res


def admis(r):
    d, f = r["deux"], r["fin5"]
    return (d["cycle4"] > 0.9 and d["fausse"] < 0.05 and d["sans_lien"] < 0.05 and d["juste"] >= f["juste"] - 0.02
            and d["cout"] < f["cout"] and r["gain_grains_bas"] > 0)


def main():
    res = json.loads(OUT.read_text())["resultats"] if OUT.exists() else []
    faits = {(r["n"], r["m"], r["rho"]) for r in res}
    reste = [(n, m, rho) for n in DIMS for m in BATTEMENTS for rho in PARTS if (n, m, rho) not in faits]
    total = len(res) + len(reste)
    with Pool(10) as groupe:
        for r in groupe.imap_unordered(mesurer, reste):
            res.append(r)
            res.sort(key=lambda r: (r["n"], r["m"], r["rho"]))
            OUT.write_text(json.dumps({"mondes": c.MONDES, "graine": c.GRAINE, "resultats": res}, indent=1))
            d, f = r["deux"], r["fin5"]
            print(f"[{len(res)}/{total}] n {r['n']} m {r['m']} rho {r['rho']} places {r['places']:.1f} | cycle4 "
                  f"{d['cycle4']:.2f} (liste {d['cycle4_liste']:.2f}) fausse {d['fausse']:.2f} juste {d['juste']:.2f} coût "
                  f"{d['cout']:.0f} grains {d['grains2']:.1f}/{d['grains34']:.1f} | fin×5 cycle4 {f['cycle4']:.2f} juste "
                  f"{f['juste']:.2f} coût {f['cout']:.0f}{'  ADMIS' if admis(r) else ''}", flush=True)


if __name__ == "__main__":
    main()
