"""Lectures de E1 sur les fréquences vraies, sans modèle (Journal §14). Exploratoire, mondes déjà regardés.

1. Projection idéalisée : « oui » si P(F|v)·q1 > P(B|v), q1 = (1-λ)·P(B|F,v) + λ·P(B|F).
2. Règle unique à un paramètre : score(X) = P(X|v) / P(X)^α, sur la conjonction et sur le garde-fou.

Usage : OMP_NUM_THREADS=1 python scripts/diag_lectures_E1.py
"""
import json
from pathlib import Path

import numpy as np

import banc_E1_n8 as b

GRAINES = range(30001, 30201)
LAMBDAS = (0, 0.25, 0.5, 0.75, 0.9, 1.0)
ALPHAS = (0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
OUT = Path(__file__).resolve().parents[1] / "docs" / "results" / "diag_lectures_E1.json"


def compte(oui, ref, masques):
    return [[int((oui == ref)[m].sum()), int(m.sum())] for m in masques]


def main():
    E_l, E_a, G_a = [], [], []
    for graine in GRAINES:
        J = b.monde(graine)
        cible, temoin, ref, ignore = b.banc(J)
        if cible.sum() < b.MIN_ITEMS or temoin.sum() < b.MIN_ITEMS:
            continue
        pv = b.M @ J
        fv = (b.M @ (J[:, None] * b.X)) / pv[:, None]
        pf, pb = fv[:, b.F], fv[:, b.B]
        pfb_v = (b.M @ (J[:, None] * (b.X[:, b.F] * b.X[:, b.B]))) / pv[:, None]
        m = J @ b.X
        pfb = J @ (b.X[:, b.F] * b.X[:, b.B])
        e1 = [[g & d for g in (cible, temoin)] for d in (ref != ignore, ref == ignore)]
        proba = pb > pf + b.EPS
        confirme = pb / m[b.B] > pf / m[b.F] + b.EPS
        garde = [b.LIBRE & d for d in (proba != confirme, proba == confirme)]
        bf, cond = pfb / m[b.F], pfb_v / np.maximum(pf, 1e-300)
        E_l.append([[compte(pf * ((1 - l) * cond + l * bf) > pb + b.EPS, ref, c) for c in e1] for l in LAMBDAS])
        E_a.append([[compte(pfb_v / pfb**a > pb / m[b.B]**a * (1 + 1e-12), ref, c) for c in e1] for a in ALPHAS])
        G_a.append([[compte(pb / m[b.B]**a > pf / m[b.F]**a * (1 + 1e-12), proba, [c]) for c in garde] for a in ALPHAS])

    rng = np.random.default_rng(0)
    tirages = rng.integers(0, len(E_l), (2000, len(E_l)))

    def scores(A, k):
        A = np.array(A, float)[:, k]                 # mondes × (div, conv) × groupes × [justes, total]

        def s(idx):
            t = A[idx].sum(axis=0)
            return (t[..., 0] / t[..., 1]).mean(axis=1)

        bas = np.percentile([s(i) for i in tirages], 2.5, axis=0)
        return {"score": s(np.arange(len(A))).tolist(), "bas": bas.tolist()}

    res = {"mondes": len(E_l),
           "oubli": {str(l): scores(E_l, k) for k, l in enumerate(LAMBDAS)},
           "alpha": {str(a): {"E1": scores(E_a, k), "garde": scores(G_a, k)} for k, a in enumerate(ALPHAS)}}
    OUT.write_text(json.dumps(res, indent=1))
    for l, r in res["oubli"].items():
        print(f"λ={l:4s}  E1 div {r['score'][0]:.2f} [{r['bas'][0]:.2f}]  conv {r['score'][1]:.2f} [{r['bas'][1]:.2f}]")
    for a, r in res["alpha"].items():
        print(f"α={a:4s}  E1 div {r['E1']['score'][0]:.2f} [{r['E1']['bas'][0]:.3f}] conv {r['E1']['score'][1]:.2f}   "
              f"garde div {r['garde']['score'][0]:.2f} [{r['garde']['bas'][0]:.3f}] conv {r['garde']['score'][1]:.2f}")


if __name__ == "__main__":
    main()
