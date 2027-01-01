"""E1 quand une trace réveillée n'est examinée que sur m des attributs de la description (Journal §60).

Calcul exact sur les fréquences vraies (mémoire illimitée), sans apprentissage. Pour chaque candidat X (« F et B », « B »),
on réveille des traces contenant X et on examine m attributs de la description v, tirés au hasard :
q_X = moyenne, sur les m-sous-ensembles S de v, de P(v_S | X).
Deux réponses : « une » = une trace par candidat jusqu'à ce qu'un seul concorde ; « beaucoup » = oui si q_FB > q_B.

Usage : OMP_NUM_THREADS=1 python scripts/explo_m_places_E1.py
"""
import json
from itertools import combinations
from pathlib import Path

import numpy as np

import banc_E1_n8 as b

OUT = Path(__file__).resolve().parents[1] / "docs" / "results" / "explo_m_places_E1.json"


def ressemblances(J, m):
    """q_FB et q_B, contextes × paires (F, B)."""
    accord = [(b.X[:, a] == val).T for a, val in b.CONTEXTES]                       # contexte : 3 × 256
    G = np.array([np.mean([A[list(S)].all(axis=0) for S in combinations(range(3), m)], axis=0) for A in accord])
    res = []
    for masque in (b.X[:, b.F] * b.X[:, b.B], b.X[:, b.B]):                         # 256 × paires
        p = J[:, None] * masque
        res.append(G @ (p / p.sum(axis=0)))
    return res


def main():
    lignes = {(m, r): [] for m in (1, 2, 3) for r in ("une", "beaucoup")}
    for graine in range(30001, 30201):
        J = b.monde(graine)
        cible, temoin, ref, ignore = b.banc(J)
        if cible.sum() < b.MIN_ITEMS or temoin.sum() < b.MIN_ITEMS:
            continue
        items, div = cible | temoin, ref != ignore
        for m in (1, 2, 3):
            qfb, qb = ressemblances(J, m)
            a, c = qfb * (1 - qb), qb * (1 - qfb)
            for r, oui in (("une", a / (a + c)), ("beaucoup", (qfb > qb * (1 + 1e-12)).astype(float))):
                cases = []
                for d in (div, ~div):
                    for attendu in (True, False):
                        k = items & d & (ref == attendu)
                        cases.append(((oui if attendu else 1 - oui)[k].sum(), k.sum()))
                lignes[m, r].append(cases)
    rng, res = np.random.default_rng(0), {}
    for (m, r), L in lignes.items():
        A = np.array(L, float)                                   # mondes × 4 cases × (justes, total)
        s = lambda i: A[i].sum(axis=0)[:, 0] / A[i].sum(axis=0)[:, 1]
        v = s(np.arange(len(A)))
        bas = np.percentile([s(rng.integers(0, len(A), len(A))) for _ in range(2000)], 2.5, axis=0)
        n = A.sum(axis=0)[:, 1].astype(int)
        print(f"m {m} {r:8s} " + "  ".join(f"{nom} {x:.3f} [{y:.3f}] n {k}"
              for nom, x, y, k in zip(("div oui", "div non", "conv oui", "conv non"), v, bas, n)), flush=True)
        res[f"m{m}_{r}"] = {"score": v.tolist(), "bas": bas.tolist(), "items": n.tolist(), "mondes": len(A)}
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
