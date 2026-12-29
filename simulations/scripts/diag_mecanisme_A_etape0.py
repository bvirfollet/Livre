"""Dépouillement et diagnostic de l'étape 0 du mécanisme A (Cahier d'admissibilité, §10.8).

1. Tableau et stabilité entre initialisations, relus dans docs/results/explo_mecanisme_A_etape0.json.
2. Témoin « oubli du contexte » avec f et p vrais.
3. Diagnostic de q1 contre P(B|F,v) : l'apprentissage (16, 4) est rejoué à l'identique, et vérifié contre le JSON.

Usage : OMP_NUM_THREADS=1 python scripts/diag_mecanisme_A_etape0.py
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import explo_mecanisme_A_etape0 as A  # noqa: E402

D_R = (16, 4)  # perte de prédiction la plus basse
X = A.X


def filtre(*conditions):
    return np.all([X[:, a] == v for a, v in conditions], axis=0)


def p_cond(vrai, j, *conditions):
    """P(x_j = 1 | conditions)."""
    m = filtre(*conditions)
    return vrai[m & (X[:, j] == 1)].sum() / vrai[m].sum()


def accord(E):
    """Accord moyen entre initialisations des verdicts par item, et accord attendu au hasard."""
    obs = np.mean([(E[i] == E[j]).mean() for i, j in itertools.combinations(range(len(E)), 2)])
    e = E.mean()
    return obs, e * e + (1 - e) ** 2


def depouillement(res):
    paires = np.triu_indices(A.N_INIT, 1)
    for d, r in sorted(A.CONFIGS):
        R = res[f"{d}|{r}"]
        g = lambda f: np.array([x[f] for x in R], float)
        mondes = {}
        for x in R:
            mondes.setdefault(x["monde"], []).append(x)
        tient = (g("E1_cible") >= .8) & (g("E1_temoin") >= .8) & (g("E2") >= .05) & (g("E3") >= .05)
        obs, hasard, ec, et, rec, q1 = [], [], [], [], [], []
        for L in mondes.values():
            a, h = accord(np.array([x["err_cible"] + x["err_temoin"] for x in L]))
            obs.append(a)
            hasard.append(h)
            ec.append(np.std([x["E1_cible"] for x in L]))
            et.append(np.std([x["E1_temoin"] for x in L]))
            rec.append(np.corrcoef([x["overlap"] for x in L])[paires].mean())
            Q = np.array([x["q1"] for x in L])
            q1.append(np.corrcoef(Q[:, (Q >= 0).all(0)])[paires].mean())
        rang = np.array([x["rangs"] for x in R])
        print(f"d={d} r={r} : perte {g('perte').mean():.4f} calibration {g('calib').mean():.3f} | "
              f"E1 {g('E1_cible').mean():.2f}/{g('E1_temoin').mean():.2f} | "
              f"oubli (f,p appris) {g('oubli_cible').mean():.2f}/{g('oubli_temoin').mean():.2f} | "
              f"E2 {np.median(g('E2')):.3f} E3 {np.median(g('E3')):.3f} | rang {rang.mean():.2f} | "
              f"tient E1-E3 {tient.sum()}/{len(R)}\n"
              f"    stabilité : accord {np.mean(obs):.2f} (hasard {np.mean(hasard):.2f}) | écart-type E1 "
              f"{np.mean(ec):.2f}/{np.mean(et):.2f} | corr. recouvrements {np.mean(rec):.2f}, q1 {np.mean(q1):.2f}")


def oubli_vrai(M):
    acc = []
    for _, vrai, cibles, temoins in M:
        err = lambda F, B, v: p_cond(vrai, B, *v) < p_cond(vrai, B, (F, 1)) * p_cond(vrai, F, *v)
        acc.append((np.mean([err(*i) for i in cibles]), np.mean([not err(*i) for i in temoins])))
    acc = np.array(acc)
    print("oubli, f et p vrais : %.2f/%.2f, mondes tenant E1 %d/%d" % (*acc.mean(0), (acc >= .8).all(1).sum(), len(acc)))


def diagnostic_q1(M, res):
    d, r = D_R
    U, V, H, _ = A.apprend(M, d, r, seed=1)
    enregistre = res[f"{d}|{r}"]
    calib, items, ecart = [], {"cible": [], "temoin": []}, 0.0
    for w, (_, vrai, cibles, temoins) in enumerate(M):
        for i in range(A.N_INIT):
            k = w * A.N_INIT + i
            Pi = [V[k][j] @ V[k][j].T for j in range(A.N)]

            def psi(v):
                s = sum(U[k][a, val] for a, val in v)
                return s / np.linalg.norm(s)

            for j in range(A.N):
                for trois in itertools.combinations([a for a in range(A.N) if a != j], 3):
                    for vals in itertools.product([0, 1], repeat=3):
                        v = tuple(zip(trois, vals))
                        calib.append((((Pi[j] @ psi(v)) ** 2).sum(), p_cond(vrai, j, *v)))
            erreurs = []
            for nom, liste in (("cible", cibles), ("temoin", temoins)):
                verdicts = []
                for F, B, v in liste:
                    f, p, conj, _, _ = A.E.juge(Pi, psi(v), F, B)
                    verdicts.append(conj > p + A.EPS)
                    items[nom].append((f, p, conj / f if f > p else np.nan, p_cond(vrai, B, (F, 1), *v),
                                       p_cond(vrai, B, (F, 1)), p_cond(vrai, F, *v), p_cond(vrai, B, *v)))
                erreurs.append(np.mean(verdicts))
            # reproduction : mêmes E1 que dans le fichier de résultats
            ecart = max(ecart, abs(erreurs[0] - enregistre[k]["E1_cible"]),
                        abs((1 - erreurs[1]) - enregistre[k]["E1_temoin"]))
    assert ecart < 1e-12, f"apprentissage non reproduit : écart {ecart}"
    print(f"(d, r) = {D_R} rejoué à l'identique (écart E1 max {ecart:.1e})")
    a = np.array(calib)
    for lo, hi in ((0, .1), (.1, .3), (.3, .7), (.7, .9), (.9, 1.01)):
        m = (a[:, 1] >= lo) & (a[:, 1] < hi)
        print(f"  calibration, vrai dans [{lo}, {hi}) : P {a[m, 0].mean():.2f} (vrai {a[m, 1].mean():.2f}), "
              f"erreur absolue {np.abs(a[m, 0] - a[m, 1]).mean():.3f}")
    for nom, L in items.items():
        z = np.array(L)
        m = ~np.isnan(z[:, 2])  # F lu en premier
        seuil = z[m, 1] / z[m, 0]
        print(f"  {nom} : f {z[:, 0].mean():.2f} (vrai {z[:, 5].mean():.2f}) p {z[:, 1].mean():.2f} "
              f"(vrai {z[:, 6].mean():.2f}) | médianes : q1 {np.nanmedian(z[:, 2]):.2f}, p/f {np.median(seuil):.2f}, "
              f"P(B|F,v) {np.median(z[:, 3]):.2f}, P(B|F) {np.median(z[:, 4]):.2f}, "
              f"|q1 - P(B|F,v)| {np.median(np.abs(z[m, 2] - z[m, 3])):.2f} | part q1 > p/f {np.mean(z[m, 2] > seuil):.2f}")


def main():
    res = json.loads(A.OUT.read_text())
    M = A.mondes()
    depouillement(res)
    oubli_vrai(M)
    diagnostic_q1(M, res)


if __name__ == "__main__":
    main()
