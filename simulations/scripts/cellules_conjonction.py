"""Cellules de conjonction et symboles : E1, E5 et E4 sur un seul flux, avec un seul oubli (Journal §73). Exploratoire.

Présence f : conjonctions de 1 à 3 éléments présents ensemble. Succession g : paires. Symbole : réponse d'une cellule
d'ordre 3 de force ≥ σ, qui compte alors avec B et avec F et B. Tous les T instants : × γ, cellule coupée sous τ.
E1 : un attribut de la description (m = 1). E5 : rappel vers l'aval, phases r^k, lecture du gros grain au fin.

Approximation numérique provisoire : recherche du maximum sur une grille de places.

Usage : OMP_NUM_THREADS=1 python scripts/cellules_conjonction.py
"""
import itertools
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import banc_E1_n8 as b
import comparaison_deux_grains as g
import reserve_unique as ru

N, INSTANTS, PART_SCENES, GAMMA, TAU = 256, 3000, 0.5, 0.5, 0.3
PERIODES, SEUILS, MONDES, GRAINE, URGENCES = (50, 200, 800, 0), (3, 20), 200, 70001, (1, 2, 3, 5)
OUT = Path(__file__).resolve().parents[1] / "docs" / "results" / "cellules_conjonction.json"

# cellules de présence : (attributs, valeurs) d'ordre 1 à 3, et quelles situations (256) les activent
CLES = [(a, v) for k in (1, 2, 3) for a in itertools.combinations(range(b.N), k) for v in itertools.product((0, 1), repeat=k)]
INDICE = {c: i for i, c in enumerate(CLES)}
ACTIVE = np.array([np.all(b.X[:, a] == v, axis=1) for a, v in CLES], float)                  # cellules × 256
TRIPLETS = np.array([INDICE[a, v] for a, v in b.CONTEXTES])                                    # les 448 descriptions
DESCRIPTIONS = b.M > 0                                                                         # 448 × 256


def _cellule(*liaisons):
    a, v = zip(*sorted(liaisons))
    return INDICE[a, v]


# E1 : pour chaque (description, paire F-B, attribut i) la cellule « X et a_i » et la cellule « X et non a_i » (-1 : sans objet)
def _tables():
    t = {nom: np.zeros((448, 56, 3), int) for nom in ("fb_oui", "fb_non", "b_oui", "b_non")}
    for c, (attrs, vals) in enumerate(b.CONTEXTES):
        for p, (f, bb) in enumerate(b.PAIRES):
            if f in attrs or bb in attrs:
                continue
            for i, (a, v) in enumerate(zip(attrs, vals)):
                t["fb_oui"][c, p, i], t["fb_non"][c, p, i] = (_cellule((f, 1), (bb, 1), (a, w)) for w in (v, 1 - v))
                t["b_oui"][c, p, i], t["b_non"][c, p, i] = (_cellule((bb, 1), (a, w)) for w in (v, 1 - v))
    return t


TABLES = _tables()


class Cellules:
    def __init__(self, sigma):
        self.sigma = sigma
        self.f = np.zeros(len(CLES))
        self.g = np.zeros((16, 16))
        self.symbole = np.zeros(448, bool)
        self.n_s, self.n_b, self.n_fb = np.zeros(448), np.zeros((448, b.N)), np.zeros((448, 56))

    def voir_scene(self, etat):
        parle = np.flatnonzero(self.symbole & DESCRIPTIONS[:, etat])     # symboles déjà formés et présents
        self.n_s[parle] += 1
        self.n_b[parle] += b.X[etat]
        self.n_fb[parle] += b.X[etat, b.F] * b.X[etat, b.B]
        self.f += ACTIVE[:, etat]
        self.symbole |= self.f[TRIPLETS] >= self.sigma

    def voir_paire(self, u, v):
        self.g[u, v] += 1

    def oublier(self):
        for x in (self.f, self.g, self.n_s, self.n_b, self.n_fb):
            x *= GAMMA
            x[x < TAU] = 0
        morts = self.f[TRIPLETS] == 0
        self.symbole[morts] = False
        self.n_s[morts], self.n_b[morts], self.n_fb[morts] = 0, 0, 0

    def reponses_E1(self):
        q = []
        for x in ("fb", "b"):
            oui, non = self.f[TABLES[x + "_oui"]], self.f[TABLES[x + "_non"]]
            q.append(np.divide(oui, oui + non, out=np.zeros_like(oui), where=oui + non > 0).mean(axis=2))
        a, d = q[0] * (1 - q[1]), q[1] * (1 - q[0])
        une = np.divide(a, a + d, out=np.full_like(a, 0.5), where=a + d > 0)
        return une, np.where(np.abs(q[0] - q[1]) <= 1e-12, 0.5, (q[0] > q[1]).astype(float))

    def controle_E4(self):
        """(part des questions du banc ayant un symbole compté, violations d'inclusion)."""
        connu = self.n_s > 0
        return connu, int((self.n_fb[connu] > self.n_b[connu][:, b.B] + 1e-9).sum())


class Rappel(g.Suite):
    """Phases rappelées depuis un contexte, comparées du gros grain au fin."""

    def __init__(self, succession, contexte, theta, rng):
        self.n, self.m, self.rng, self.longueur, self.theta = len(theta), 1, rng, len(succession), theta
        r = np.exp(1j * theta)
        z = np.zeros((len(succession), len(theta)), complex)
        z[contexte] = 1
        for _ in range(len(succession)):
            somme = (succession.T @ z) * r                          # vers l'aval seulement
            norme = np.abs(somme)
            z = np.divide(somme, norme, out=np.zeros_like(somme), where=norme > 1e-9)
            z[contexte] = 1
        self.atteint = np.abs(z).max(axis=1) > 0
        self.accord = z

    def ordre(self, x, y, composantes, k, decalage):
        grille = np.arange(-g.MARGE + decalage, self.longueur + g.MARGE, k)
        profils = (np.exp(-1j * np.outer(grille, self.theta[composantes])) @ self.accord[[x, y]][:, composantes].T).real
        px, py = grille[profils.argmax(axis=0)]
        return None if px == py else float(px < py)

    def premier(self, x, y):
        """(x d'abord : 1 ou 0, grains dépensés, assuré)."""
        if not (self.atteint[x] and self.atteint[y]):
            un = self.atteint[x] != self.atteint[y]
            return (float(self.atteint[x]) if un else 0.5), 0, un
        r, grains, _, sur = self.comparer(x, y, g.GRAINS)
        return (r if sur else 0.5), grains, sur


def questions_E5(cellules, theta, rng):
    succession = (cellules.g > 0).astype(float)
    rappels = {}

    def poser(ctx, x, y):                                    # x juste en premier
        if ctx not in rappels:
            rappels[ctx] = Rappel(succession, ctx, theta, rng)
        inverse = rng.random() < 0.5
        r, grains, sur = rappels[ctx].premier(*((y, x) if inverse else (x, y)))
        return (1 - r if inverse and sur else r), grains, sur

    c, cy = ru.CHAINE, ru.CYCLE
    q = {(d, x): poser(c[0], c[x], c[x + d]) for d in (2, 3, 4) for x in range(2, 8 - d)}
    quat = [poser(cy[i], cy[(i + 2) % 4], cy[(i + 3) % 4]) for i in range(4)]
    (p, r), (s, t) = ru.COURTES
    etr = [poser(p, s, t), poser(p, t, s), poser(s, p, r), poser(s, r, p)]
    res = {}
    for j in URGENCES:
        juste = lambda L: float(np.mean([v if sur and gr <= j else 0.5 for v, gr, sur in L]))
        res[j] = {"d2": juste([q[k] for k in q if k[0] == 2]), "d34": juste([q[k] for k in q if k[0] > 2]),
                  "d2_x": juste([q[k] for k in q if k[0] == 2 and k[1] < 4]),
                  "d34_x": juste([q[k] for k in q if k[0] > 2 and k[1] < 4]),
                  "juste": juste(list(q.values()) + quat), "cycle4": juste(quat),
                  "sans_lien": float(np.mean([sur and gr <= j for _, gr, sur in etr]))}
    return res


def monde(periode, sigma, graine, instants=INSTANTS):
    joint = b.monde(graine)
    rng = np.random.default_rng([graine, 73])
    cellules = Cellules(sigma)
    for t in range(1, instants + 1):
        if rng.random() < PART_SCENES:
            cellules.voir_scene(int(rng.choice(256, p=joint)))
        else:
            cellules.voir_paire(*ru.PAIRES[rng.integers(len(ru.PAIRES))])
        if periode and t % periode == 0:
            cellules.oublier()
    une, beaucoup = cellules.reponses_E1()
    theta = g.RAPIDE * 2.0 ** -rng.uniform(0, g.OCTAVES, N) * rng.choice((-1, 1), N)
    connu, violations = cellules.controle_E4()
    cible, temoin, ref, _ = b.banc(joint)
    items = (cible | temoin).sum(axis=1)
    return {"une": ru.cases_E1(joint, une), "beaucoup": ru.cases_E1(joint, beaucoup),
            "E5": questions_E5(cellules, theta, rng), "E4_couvert": float(items[connu].sum() / items.sum()),
            "E4_violations": violations, "erreur_standard_cibles": float(une[cible].mean()) if cible.any() else None,
            "cellules": int((cellules.f > 0).sum()), "symboles": int(cellules.symbole.sum())}


def _monde(a):
    return monde(*a)


def resumer(periode, sigma, R):
    tirages = np.random.default_rng(0).integers(0, len(R), (2000, len(R)))
    res = {"periode": periode, "sigma": sigma}
    for nom in ("une", "beaucoup"):
        A = np.array([r[nom] for r in R], float)
        somme = A[tirages].sum(axis=1)
        res[nom] = {"score": (A[..., 0].sum(0) / A[..., 1].sum(0)).tolist(),
                    "bas": np.percentile(somme[..., 0] / somme[..., 1], 2.5, axis=0).tolist()}
    res["E5"] = {}
    for j in URGENCES:
        e = {k: float(np.mean([r["E5"][j][k] for r in R])) for k in R[0]["E5"][j]}
        for nom, a, c in (("distance_bas", "d34", "d2"), ("distance_x_egal_bas", "d34_x", "d2_x")):
            diff = np.array([r["E5"][j][a] - r["E5"][j][c] for r in R])
            e[nom] = float(np.percentile(diff[tirages].mean(axis=1), 2.5))
        res["E5"][str(j)] = e
    res["E4_violations"] = int(sum(r["E4_violations"] for r in R))
    res["erreur_standard_cibles"] = float(np.mean([r["erreur_standard_cibles"] for r in R
                                                   if r["erreur_standard_cibles"] is not None]))
    for k in ("E4_couvert", "cellules", "symboles"):
        res[k] = float(np.mean([r[k] for r in R]))
    return res


def main():
    res, debut = [], time.time()
    reglages = [(p, s) for p in PERIODES for s in SEUILS]
    with Pool(10) as groupe:
        for periode, sigma in reglages:
            R = list(groupe.imap(_monde, [(periode, sigma, GRAINE + w) for w in range(MONDES)], chunksize=5))
            res.append(resumer(periode, sigma, R))
            OUT.write_text(json.dumps({"mondes": MONDES, "graine": GRAINE, "resultats": res}, indent=1))
            r = res[-1]
            e = r["E5"]["5"]
            print(f"[{len(res)}/{len(reglages)}] {time.time() - debut:.0f} s T {periode:4d} σ {sigma:2d} cellules "
                  f"{r['cellules']:.0f} symboles {r['symboles']:.0f} | E1 une " + "/".join(f"{x:.3f}" for x in r["une"]["bas"])
                  + " beaucoup " + "/".join(f"{x:.3f}" for x in r["beaucoup"]["bas"])
                  + f" | E5 juste {e['juste']:.2f} cycle {e['cycle4']:.2f} sans lien {e['sans_lien']:.2f} dist bas j1,2,3 "
                  + " ".join(f"{r['E5'][j]['distance_bas']:+.3f}/{r['E5'][j]['distance_x_egal_bas']:+.3f}" for j in "123")
                  + f" | E4 couvert {r['E4_couvert']:.2f} violations {r['E4_violations']} (erreur standard cibles "
                    f"{r['erreur_standard_cibles']:.2f})", flush=True)


if __name__ == "__main__":
    main()
