"""Recompte du banc E1 à 8 attributs (Cahier §3 et §7 ; Journal §10.27 et §10.29), sur les fréquences vraies, sans modèle.

Monde : K causes (3 à 8), attributs binaires indépendants dans chaque cause sauf 2 paires disjointes, rendues
dépendantes sans changer leurs marginales. Item : (F, B, v), v = 3 attributs connus parmi les 6 autres.

Usage : OMP_NUM_THREADS=1 python scripts/banc_E1_n8.py [--mondes 200]
"""
import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np

N, KAPPA, EPS = 8, 1.5, 1e-12
MIN_ITEMS = 10  # cibles et témoins requis pour retenir un monde
GRAINE0 = 30001
OUT = Path(__file__).resolve().parents[1] / "docs" / "results" / "banc_E1_n8.json"

X = np.array(list(itertools.product([0, 1], repeat=N)))                      # 256 × 8
CONTEXTES = [(a, val) for a in itertools.combinations(range(N), 3)
             for val in itertools.product([0, 1], repeat=3)]                 # 448
M = np.array([np.all(X[:, a] == val, axis=1) for a, val in CONTEXTES], float)  # 448 × 256
PAIRES = list(itertools.permutations(range(N), 2))                           # 56
F, B = np.array(PAIRES).T
LIBRE = np.array([[f not in a and b not in a for f, b in PAIRES] for a, _ in CONTEXTES])  # 448 × 56


def monde(graine):
    """Loi jointe des 256 situations."""
    rng = np.random.default_rng(graine)
    K = int(rng.integers(3, 9))
    poids = rng.dirichlet(np.ones(K))
    joint = np.zeros(len(X))
    for w in poids:
        p = rng.beta(0.5, 0.5, size=N)
        ordre = rng.permutation(N)
        loi = np.where(X == 1, p, 1 - p)
        bloc = np.prod(loi[:, ordre[4:]], axis=1)
        for i, j in (ordre[0:2], ordre[2:4]):
            produit = p[i] * p[j]
            borne = min(p[i], p[j]) if rng.random() < 0.5 else max(0.0, p[i] + p[j] - 1)
            p11 = produit + rng.uniform(0.3, 0.8) * (borne - produit)
            table = np.array([[1 - p[i] - p[j] + p11, p[j] - p11], [p[i] - p11, p11]])
            bloc *= table[X[:, i], X[:, j]]
        joint += w * bloc
    return joint / joint.sum()


def banc(joint):
    """Tableaux 448 × 56 : cibles, témoins, réponse de référence, réponse d'« ignorer B »."""
    pv = M @ joint                                              # P(v)
    pvx = M @ (joint[:, None] * X)                              # P(v, x_j = 1)
    pvfb = M @ (joint[:, None] * (X[:, F] * X[:, B]))           # P(v, F, B)
    m = joint @ X                                               # P(x_j = 1)
    pfb = joint @ (X[:, F] * X[:, B])                           # P(F, B)
    f_v = pvx / pv[:, None]                                     # P(x_j = 1 | v)
    pf, pb = f_v[:, F], f_v[:, B]
    rf, rb = pf / m[F], pb / m[B]                               # P(v|F)/P(v), P(v|B)/P(v)
    with np.errstate(invalid="ignore", divide="ignore"):
        c = pvfb / pvx[:, B]                                    # P(F | B, v)
    g = pfb / m[B]                                              # P(F | B)
    base = LIBRE & (rb <= 1 / KAPPA + EPS)
    cible = base & (rf >= KAPPA - EPS) & (pf > pb)
    temoin = base & (rf <= 1 + EPS)
    return cible, temoin, c > g + EPS, pf > m[F] + EPS


def effectifs(joint):
    """[cibles divergentes, cibles convergentes, témoins divergents, témoins convergents]."""
    cible, temoin, ref, ignore = banc(joint)
    div = ref != ignore
    return [int((groupe & d).sum()) for groupe in (cible, temoin) for d in (div, ~div)]


def raccourcis(joint):
    """Réponses de règles qui ne conditionnent pas sur B dans le contexte v (contrôles)."""
    pv = M @ joint
    f_v = (M @ (joint[:, None] * X)) / pv[:, None]
    pf, pb = f_v[:, F], f_v[:, B]
    m = joint @ X
    g = (joint @ (X[:, F] * X[:, B])) / m[B]
    return {"P(F|v) > P(B|v)": pf > pb + EPS, "P(F|v) > P(F|B)": pf > g + EPS, "P(F|v) > 0,5": pf > 0.5,
            "toujours oui": np.ones_like(pf, bool)}


def scores(graines):
    """S_div et S_conv des raccourcis, items mis en commun."""
    cumul = {}
    for graine in graines:
        joint = monde(graine)
        cible, temoin, ref, ignore = banc(joint)
        for nom, rep in raccourcis(joint).items():
            c = cumul.setdefault(nom, np.zeros((2, 2, 2)))  # [div/conv][cible/témoin][justes, total]
            for i, d in enumerate((ref != ignore, ref == ignore)):
                for j, groupe in enumerate((cible, temoin)):
                    s = groupe & d
                    c[i, j] += (rep[s] == ref[s]).sum(), s.sum()
    return {nom: [float(np.mean(c[i, :, 0] / c[i, :, 1])) for i in range(2)] for nom, c in cumul.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mondes", type=int, default=200)
    n = ap.parse_args().mondes
    t0 = time.perf_counter()
    lignes = []
    for i, graine in enumerate(range(GRAINE0, GRAINE0 + n)):
        lignes.append([graine, *effectifs(monde(graine))])
        if i == 0 or (i + 1) % 50 == 0:
            print(f"  {i + 1}/{n} mondes, {time.perf_counter() - t0:.2f} s", flush=True)
    E = np.array(lignes)[:, 1:]
    retenu = (E[:, 0] + E[:, 1] >= MIN_ITEMS) & (E[:, 2] + E[:, 3] >= MIN_ITEMS)
    R = E[retenu]
    noms = ["cible divergente", "cible convergente", "témoin divergent", "témoin convergent"]
    print(f"mondes retenus : {retenu.sum()}/{n}")
    for k, nom in enumerate(noms):
        print(f"  {nom:18s} total {R[:, k].sum():7d}  par monde : médiane {np.median(R[:, k]):6.0f}  "
              f"min {R[:, k].min():4d}  max {R[:, k].max():5d}")
    print(f"  mondes avec au moins un divergent de chaque côté : {((R[:, 0] > 0) & (R[:, 2] > 0)).sum()}/{len(R)}")
    for k, nom in ((0, "cibles"), (2, "témoins")):
        cumul = np.cumsum(R[:, k])
        print(f"  mondes pour 100 {nom} divergents : {int(np.searchsorted(cumul, 100)) + 1}")
        print(f"  part du plus gros monde dans les {nom} divergents : {R[:, k].max() / cumul[-1]:.2f}")
    s = scores([ligne[0] for ligne, r in zip(lignes, retenu) if r])
    for nom, (div, conv) in s.items():
        print(f"  raccourci {nom:18s} S_div {div:.2f}  S_conv {conv:.2f}")
    OUT.write_text(json.dumps({"graine0": GRAINE0, "colonnes": ["graine"] + noms,
                               "retenus": int(retenu.sum()), "raccourcis": s, "mondes": lignes}))
    print(f"écrit {OUT} ({time.perf_counter() - t0:.1f} s)")


if __name__ == "__main__":
    main()
