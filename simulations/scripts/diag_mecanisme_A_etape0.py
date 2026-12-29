"""Dépouillement et diagnostic de l'étape 0 du mécanisme A (Cahier d'admissibilité, §10.8).

1. Tableau et stabilité entre initialisations, relus dans docs/results/explo_mecanisme_A_etape0.json.
2. Témoin « oubli du contexte » avec f et p vrais.
3. Diagnostic de q1 contre P(B|F,v) : l'apprentissage (16, 4) est rejoué à l'identique, et vérifié contre le JSON.

4. Géométrie de la projection (§10.9), sur les cibles : identité p = f·q1 + (1-f)·q0 + I, alignement des images dans B,
   comparaison de Π_F·psi_v à l'état psi_{v,F} obtenu en ajoutant le code de F, part hors du sous-espace des codes.

5. Cibles contre témoins (§10.10) : cos(phi), seuil -y/(2x) et verdict, par configuration ; séparation par monde.

6. Surprise de l'indice, -log P(v), cibles contre témoins (§10.12) : fréquences vraies seules, sans modèle.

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


def geometrie(M, d, r):
    """Sur les cibles : ce que fait la projection sur F, comparé à un conditionnement."""
    U, V, _, _ = A.apprend(M, d, r, seed=1)
    L = []
    for w, (_, vrai, cibles, _t) in enumerate(M):
        for i in range(A.N_INIT):
            k = w * A.N_INIT + i
            Pi = [V[k][j] @ V[k][j].T for j in range(A.N)]
            def engendre(codes):
                base, sv, _ = np.linalg.svd(codes.reshape(-1, d).T, full_matrices=False)
                return base[:, sv > 1e-8 * sv[0]]

            tous = engendre(U[k])
            # la question B n'est entraînée que sur des états sans code de B : sous-espace des autres codes
            sans = [engendre(np.delete(U[k], B, axis=0)) for B in range(A.N)]

            def psi(v):
                s = sum(U[k][a, val] for a, val in v)
                return s / np.linalg.norm(s)

            for F, B, v in cibles:
                x, xF = psi(v), psi(v + ((F, 1),))
                a = Pi[F] @ x
                b = x - a
                qa, qb = Pi[B] @ a, Pi[B] @ b
                f, p = a @ a, (Pi[B] @ x) @ (Pi[B] @ x)
                xa, yb, I = qa @ qa, qb @ qb, 2 * qa @ qb
                assert abs(p - (xa + yb + I)) < 1e-10
                hors = a - sans[B] @ (sans[B].T @ a)
                L.append((f, p, xa / f, I / (np.sqrt(4 * xa * yb) + 1e-300), -np.sqrt(yb / (4 * xa + 1e-300)),
                          (a @ xF) ** 2 / f, (Pi[B] @ xF) @ (Pi[B] @ xF),
                          p_cond(vrai, B, (F, 1), *v), (hors @ hors) / f, (Pi[F] @ xF) @ (Pi[F] @ xF),
                          tous.shape[1], sans[B].shape[1]))
    z = np.array(L)
    f, p, q1, cos, seuil, al, qc, bayes, hors, fF, dim, dimB = z.T
    m = f > p
    print(f"(d, r) = ({d}, {r}), cibles : dimension des codes {dim.mean():.1f} (hors B : {dimB.mean():.1f}) ; identité p = f q1 + (1-f) q0 + I vérifiée")
    print(f"  cos(images dans B) médian {np.median(cos[m]):.2f} ; seuil requis médian {np.median(seuil[m]):.2f} ; "
          f"part sous le seuil {np.mean(cos[m] < seuil[m]):.2f}")
    print(f"  cos² entre Pi_F psi_v et psi_(v,F) : médian {np.median(al[m]):.2f} ; "
          f"poids de F lu sur psi_(v,F) médian {np.median(fF):.2f}")
    print(f"  q1 (projection) {np.median(q1[m]):.2f} ; P(B) lu sur psi_(v,F) {np.median(qc):.2f} ; "
          f"vraie P(B|F,v) {np.median(bayes):.2f} | écarts absolus médians : q1-vrai {np.median(np.abs(q1 - bayes)[m]):.3f}, "
          f"composition-vrai {np.median(np.abs(qc - bayes)):.3f}")
    print(f"  part de Pi_F psi_v hors des états d'entraînement de B : médiane {np.median(hors[m]):.3f}, "
          f"90e centile {np.quantile(hors[m], .9):.3f}")


def aire(cible, temoin):
    """P(valeur cible < valeur témoin) : 0,5 = aucune séparation."""
    return np.mean(cible[:, None] < temoin[None, :]) + 0.5 * np.mean(cible[:, None] == temoin[None, :])


def cibles_temoins(M, d, r):
    U, V, _, _ = A.apprend(M, d, r, seed=1)
    tout = {"cible": [], "temoin": []}
    aires_cos, aires_marge = [], []
    for w, (_, _vrai, cibles, temoins) in enumerate(M):
        for i in range(A.N_INIT):
            k = w * A.N_INIT + i
            Pi = [V[k][j] @ V[k][j].T for j in range(A.N)]
            run = {}
            for nom, liste in (("cible", cibles), ("temoin", temoins)):
                L = []
                for F, B, v in liste:
                    x = sum(U[k][a, val] for a, val in v)
                    x = x / np.linalg.norm(x)
                    a = Pi[F] @ x
                    qa, qb = Pi[B] @ a, Pi[B] @ (x - a)
                    na, nb = np.linalg.norm(qa), np.linalg.norm(qb)
                    cos = qa @ qb / (na * nb + 1e-300)
                    premier = a @ a > (Pi[B] @ x) @ (Pi[B] @ x)  # F lu en premier
                    seuil = -nb / (2 * na + 1e-300)
                    L.append((cos, seuil, cos - seuil, premier, premier and cos < seuil, a @ a))
                run[nom] = np.array(L, float)
                tout[nom] += L
            aires_cos.append(aire(run["cible"][:, 0], run["temoin"][:, 0]))
            aires_marge.append(aire(run["cible"][:, 2], run["temoin"][:, 2]))
    print(f"(d, r) = ({d}, {r})")
    for nom, L in tout.items():
        z = np.array(L, float)
        m = z[:, 3] == 1
        print(f"  {nom:6s} : cos phi médian {np.median(z[:, 0]):+.2f} (F premier : {np.median(z[m, 0]):+.2f}) ; "
              f"part cos<0 {np.mean(z[:, 0] < 0):.2f} ; seuil médian (F premier) {np.median(z[m, 1]):+.2f} ; "
              f"F premier {m.mean():.2f} ; erreur {z[:, 4].mean():.2f} ; erreur si F premier {z[m, 4].mean():.2f}")
    print(f"  séparation par apprentissage, médiane (0,5 = aucune) : sur cos phi {np.median(aires_cos):.2f} ; "
          f"sur la marge cos phi - seuil {np.median(aires_marge):.2f}")


def surprise(M):
    """Avec un prédicteur calibré, la surprise cumulée de l'indice vaut -log P(v), quel que soit l'ordre d'arrivée."""
    aires, sc, st = [], [], []
    for _, vrai, cibles, temoins in M:
        c = np.array([-np.log(vrai[filtre(*v)].sum()) for _, _, v in cibles])
        t = np.array([-np.log(vrai[filtre(*v)].sum()) for _, _, v in temoins])
        aires.append(aire(c, t))  # P(cible < témoin)
        sc += list(c)
        st += list(t)
    aires = np.array(aires)
    print(f"surprise de l'indice -log P(v) : médiane cibles {np.median(sc):.2f}, témoins {np.median(st):.2f} | "
          f"P(cible < témoin) par monde : médiane {np.median(aires):.2f}, étendue {aires.min():.2f}-{aires.max():.2f} ; "
          f"mondes au-dessus de 0,5 : {(aires > .5).sum()}, au-dessous : {(aires < .5).sum()} sur {len(aires)}")


def main():
    res = json.loads(A.OUT.read_text())
    M = A.mondes()
    depouillement(res)
    oubli_vrai(M)
    surprise(M)
    diagnostic_q1(M, res)
    for d, r in ((8, 4), (16, 4)):
        geometrie(M, d, r)
    for d, r in ((4, 2), (8, 2), (8, 4), (16, 4)):
        cibles_temoins(M, d, r)


if __name__ == "__main__":
    main()
