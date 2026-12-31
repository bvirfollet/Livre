"""Une mémoire à traces sur E1 et E5 avec le même β (Journal §22). Exploratoire, graines jetables.

Traces = observations entières (8 attributs). Un indice réveille les traces ressemblantes : poids e^(β·accords).
E1 : P(X|indice) lue sur les traces réveillées, règle score = P(X|v) / P(X)^α.
E5 : les éléments sont des motifs de 8 bits ; la phase lie les traces vécues à la suite (§19) ; la ressemblance
entre motifs mélange les traces à la lecture.

Usage : OMP_NUM_THREADS=1 python scripts/explo_traces_E1_E5.py
"""
import json
from pathlib import Path

import numpy as np

import banc_E1_n8 as b
import explo_phase_ligne_E5 as m

BETAS = (0.5, 1, 2, 3, 5, 8, 50)
EXPERIENCES = (20, 50, 500, 2000, 20000)      # 20 : environ les traces utiles d'un oubli η = 0,1
ALPHAS = (0.3, 0.4)
MONDES_E1, MONDES_E5 = range(41001, 41041), 400
OUT = Path(__file__).resolve().parents[1] / "docs" / "results" / "explo_traces_E1_E5.json"

ACCORDS = np.array([[(b.X[:, a] == val).sum(axis=1) for a, val in b.CONTEXTES]], float)[0]   # 448 × 256


def e1(beta, n):
    poids = np.exp(beta * (ACCORDS - 3))
    cumul = {a: [] for a in ALPHAS}
    for graine in MONDES_E1:
        J = b.monde(graine)
        cible, temoin, ref, ignore = b.banc(J)
        if cible.sum() < b.MIN_ITEMS or temoin.sum() < b.MIN_ITEMS:
            continue
        q = np.random.default_rng([graine, 22]).multinomial(n, J) / n          # les traces gardées
        pv = poids @ q
        f = (poids @ (q[:, None] * b.X)) / pv[:, None]
        fb = (poids @ (q[:, None] * (b.X[:, b.F] * b.X[:, b.B]))) / pv[:, None]
        mq, mfb = q @ b.X, q @ (b.X[:, b.F] * b.X[:, b.B])
        vrai_m = J @ b.X
        pf, pb = (b.M @ (J[:, None] * b.X) / (b.M @ J)[:, None])[:, b.F], (b.M @ (J[:, None] * b.X) / (b.M @ J)[:, None])[:, b.B]
        proba, conf = pb > pf + b.EPS, pb / vrai_m[b.B] > pf / vrai_m[b.F] + b.EPS
        qf, qb = f[:, b.F], f[:, b.B]
        for a in ALPHAS:
            with np.errstate(invalid="ignore", divide="ignore"):
                oui = fb / mfb**a > qb / mq[b.B]**a * (1 + 1e-12)
                o2 = qb / mq[b.B]**a > qf / mq[b.F]**a * (1 + 1e-12)
            cumul[a].append([[[(oui == ref)[g & d].sum(), (g & d).sum()] for g in (cible, temoin)]
                             for d in (ref != ignore, ref == ignore)]
                            + [[[(o2 == proba)[b.LIBRE & d].sum(), (b.LIBRE & d).sum()]] * 2
                               for d in (proba != conf, proba == conf)])
    res, rng = {}, np.random.default_rng(0)
    for a, lignes in cumul.items():
        A = np.array(lignes, float)                 # mondes × (div, conv, garde div, garde conv) × 2 × [justes, total]
        s = lambda i: (A[i].sum(axis=0)[..., 0] / A[i].sum(axis=0)[..., 1]).mean(axis=1)
        bas = np.percentile([s(rng.integers(0, len(A), len(A))) for _ in range(2000)], 2.5, axis=0)
        res[str(a)] = {"score": s(np.arange(len(A))).tolist(), "bas": bas.tolist()}
    return res


def e5(beta, sigma=2.0, contacts=200):
    justes, cycle = {k: [0, 0] for k in (1, 2, 3, 4)}, [0, 0]
    for g in range(MONDES_E5):
        rng = np.random.default_rng([g, 22])
        for aretes, n in ((m.CHAINE, 7), (m.CYCLE, 3)):
            motifs = b.X[rng.choice(256, n, replace=False)]
            commun = (motifs[:, None, :] == motifs[None, :, :]).sum(axis=2)
            C = np.exp(beta * (commun - b.N))
            C = C / C.sum(axis=1, keepdims=True)
            H = m.apprendre(aretes, n, contacts, sigma, 0.0, rng)
            psi = C @ np.linalg.eigh(H)[1][:, -1]
            R = np.imag(psi.conj()[:, None] * (C @ H @ C.T - 1) * psi[None, :])
            if n == 7:
                for k in justes:
                    for x in range(1, 6 - k):
                        justes[k][0] += int(R[x, x + k] > 0)
                        justes[k][1] += 1
            else:
                cycle[0] += sum(int(R[x, y] > 0) for x, y in aretes)
                cycle[1] += 3
    return {"chaine": {k: j / t for k, (j, t) in justes.items()}, "cycle": cycle[0] / cycle[1]}


def main():
    res = []
    for beta in BETAS:
        r5 = e5(beta)
        c = r5["chaine"]
        print(f"β {beta:5.1f}  E5 d=1 {c[1]:.2f} d=2 {c[2]:.2f} d=3 {c[3]:.2f} d=4 {c[4]:.2f} cycle {r5['cycle']:.2f}", flush=True)
        for n in EXPERIENCES:
            r1 = e1(beta, n)
            for a, r in r1.items():
                s, bas = r["score"], r["bas"]
                ok = "passe" if min(bas) > 0.5 else ""
                print(f"         n {n:5d} α {a}  E1 div {s[0]:.2f} [{bas[0]:.3f}] conv {s[1]:.2f}  garde div {s[2]:.2f} "
                      f"[{bas[2]:.3f}] conv {s[3]:.2f}  {ok}", flush=True)
            res.append({"beta": beta, "n": n, "E1": r1, "E5": r5})
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
