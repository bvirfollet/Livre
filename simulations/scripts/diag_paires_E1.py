"""E1, garde-fou et E3 avec des statistiques de paires seulement (Journal §21). Exploratoire, sans apprentissage.

Loi d'entropie maximale ajustée aux marginales et aux paires vraies de chaque monde (36 paramètres) : meilleure
lecture possible d'une mémoire qui ne garde que des paires, sous ce principe. Ajustement par Newton sur les
256 situations : approximation numérique provisoire. Règle de lecture du §14 : score(X) = P(X|v) / P(X)^α.

Usage : OMP_NUM_THREADS=1 python scripts/diag_paires_E1.py
"""
import itertools
import json
from pathlib import Path

import numpy as np

import banc_E1_n8 as b

ALPHAS = (0, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0)
OUT = Path(__file__).resolve().parents[1] / "docs" / "results" / "diag_paires_E1.json"
PHI = np.stack([b.X[:, c].prod(axis=1) for k in (1, 2) for c in itertools.combinations(range(b.N), k)], axis=1).astype(float)


def ajuster(joint):
    cible, w = joint @ PHI, np.zeros(PHI.shape[1])
    perte = lambda w: np.log(np.exp(PHI @ w).sum()) - cible @ w
    for _ in range(100):
        u = PHI @ w
        q = np.exp(u - u.max())
        q /= q.sum()
        g = q @ PHI - cible
        if np.abs(g).max() < 1e-10:
            break
        hess = (PHI * q[:, None]).T @ PHI - np.outer(q @ PHI, q @ PHI)
        pas, t = np.linalg.solve(hess + 1e-9 * np.eye(len(w)), g), 1.0
        while perte(w - t * pas) > perte(w) and t > 1e-6:
            t /= 2
        w -= t * pas
    return q, float(np.abs(q @ PHI - cible).max())


def lois(q):
    pv = b.M @ q
    f = (b.M @ (q[:, None] * b.X)) / pv[:, None]
    fb = (b.M @ (q[:, None] * (b.X[:, b.F] * b.X[:, b.B]))) / pv[:, None]
    return f[:, b.F], f[:, b.B], fb, q @ b.X, q @ (b.X[:, b.F] * b.X[:, b.B])


def main():
    E, G, e3, ecart, err = [], [], [], 0.0, []
    for graine in range(30001, 30201):
        J = b.monde(graine)
        cible, temoin, ref, ignore = b.banc(J)
        if cible.sum() < b.MIN_ITEMS or temoin.sum() < b.MIN_ITEMS:
            continue
        q, res = ajuster(J)
        ecart = max(ecart, res)
        pf, pb, _, m, _ = lois(J)
        qf, qb, qfb, mq, qfbm = lois(q)
        items = cible | temoin
        err.append(float(np.abs(qfb / qb - lois(J)[2] / pb)[items].mean()))
        e1 = [[g & d for g in (cible, temoin)] for d in (ref != ignore, ref == ignore)]
        proba, conf = pb > pf + b.EPS, pb / m[b.B] > pf / m[b.F] + b.EPS
        e, gf = [], []
        for a in ALPHAS:
            oui = qfb / qfbm**a > qb / mq[b.B]**a * (1 + 1e-12)
            e.append([[[(oui == ref)[c].sum(), c.sum()] for c in d] for d in e1])
            o2 = qb / mq[b.B]**a > qf / mq[b.F]**a * (1 + 1e-12)
            gf.append([[[(o2 == proba)[b.LIBRE & d].sum(), (b.LIBRE & d).sum()]] for d in (proba != conf, proba == conf)])
        E.append(e)
        G.append(gf)
        paires = J @ (b.X[:, b.F] * b.X[:, b.B])
        e3.append(float(np.median(np.abs(paires / m[b.F] - paires / m[b.B]))))
    rng = np.random.default_rng(0)
    tir = rng.integers(0, len(E), (2000, len(E)))

    def scores(A, k):
        A = np.array(A, float)[:, k]

        def s(i):
            t = A[i].sum(axis=0)
            return (t[..., 0] / t[..., 1]).mean(axis=1)

        return s(np.arange(len(A))).tolist(), np.percentile([s(i) for i in tir], 2.5, axis=0).tolist()

    res = {"mondes": len(E), "ecart_ajustement_max": ecart, "erreur_c_mediane": float(np.median(err)),
           "e3_ecart_median": float(np.median(e3)),
           "alpha": {str(a): {"E1": scores(E, k), "garde": scores(G, k)} for k, a in enumerate(ALPHAS)}}
    OUT.write_text(json.dumps(res, indent=1))
    print(f"{len(E)} mondes, écart d'ajustement max {ecart:.1e}, erreur médiane sur c {res['erreur_c_mediane']:.3f}, "
          f"E3 {res['e3_ecart_median']:.3f}")
    for a, r in res["alpha"].items():
        (s, bs), (g, bg) = r["E1"], r["garde"]
        print(f"α={a:4s} E1 div {s[0]:.2f} [{bs[0]:.3f}] conv {s[1]:.2f} [{bs[1]:.3f}]   garde div {g[0]:.2f} [{bg[0]:.3f}] conv {g[1]:.2f}")


if __name__ == "__main__":
    main()
