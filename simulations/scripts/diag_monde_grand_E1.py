"""Diagnostic après résultats (Journal §79) : à 3000 instants, que valent les attributs jamais vus dans E1 ?

Variante « ignorés » : la moyenne sur les trois attributs ne porte que sur ceux qui ont été vus (même mémoire).

Usage : OMP_NUM_THREADS=1 python scripts/diag_monde_grand_E1.py
"""
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import loi_surprise as ls
import monde_grand as g

PHASE = 3000
OUT = Path(__file__).resolve().parents[1] / "docs" / "results" / "diag_monde_grand_E1.json"


def essai(graine):
    monde = g.Monde(graine)
    rng = np.random.default_rng([graine, 78])
    presence = ls.Loi(g.PARENTS, 2 * g.NA, g.REGLES["surprise"])
    it = g.items(monde, np.random.default_rng([graine, 79]))
    ci, cj = np.triu_indices(g.TENUS, 1)
    for _ in range(PHASE):                                   # même flux que monde_grand.essai, première phase
        if rng.random() < 0.5:
            attrs = rng.choice(g.NA, g.TENUS, replace=False)
            vals = monde.tirer(rng)[attrs]
            x = np.zeros(2 * g.NA)
            x[g.el(attrs, vals)] = 1
            presence.vivre(np.concatenate([g.el(attrs, vals),
                                           g.parent_paire(attrs[ci], vals[ci], attrs[cj], vals[cj])]), x)
        else:
            rng.integers(len(g.PAIRES))
    pfb, pb, suites, _, _ = it
    q, vus = [], []
    for parents in (pfb, pb):
        w = presence.w[parents]
        oui = np.take_along_axis(w, suites, axis=1)
        tot = oui + np.take_along_axis(w, suites ^ 1, axis=1)
        r = np.divide(oui, tot, out=np.zeros_like(oui), where=tot > 0)
        n = (tot > 0).sum(axis=1)
        q.append(np.divide(r.sum(axis=1), n, out=np.zeros(len(n)), where=n > 0))
        vus.append(n)
    a, d = q[0] * (1 - q[1]), q[1] * (1 - q[0])
    une = np.divide(a, a + d, out=np.full_like(a, 0.5), where=a + d > 0)
    aveugle = (vus[0] == 0) | (vus[1] == 0)
    une = np.where(aveugle, 0.5, une)                        # rien vu d'un côté : hésitation
    return {"E1": g.cases(it, une), "jamais_FB": float(1 - vus[0].mean() / 3),
            "jamais_B": float(1 - vus[1].mean() / 3), "aveugle": float(aveugle.mean())}


def main():
    with Pool(10) as groupe:
        R = groupe.map(essai, range(g.GRAINE, g.GRAINE + g.MONDES))
    tirages = np.random.default_rng(0).integers(0, len(R), (2000, len(R)))
    A = np.array([r["E1"] for r in R], float)
    somme = A[tirages].sum(axis=1)
    res = {"score": (A[..., 0].sum(0) / A[..., 1].sum(0)).tolist(),
           "bas": np.percentile(somme[..., 0] / somme[..., 1], 2.5, axis=0).tolist()}
    for k in ("jamais_FB", "jamais_B", "aveugle"):
        res[k] = float(np.mean([r[k] for r in R]))
    OUT.write_text(json.dumps(res, indent=1))
    print(res)


if __name__ == "__main__":
    main()
