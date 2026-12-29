"""Étape 0 exploratoire : après apprentissage sur le flux (§10.13), mémoire gelée, lecture de E1 à E3.

Analyse préalable : docs/Cahier_admissibilite.md §10.16. Graines jetables, aucun seuil ajusté.
*Approximations numériques provisoires* : diagonalisation exacte, questions rafraîchies tous les RAFRAICHI pas,
d et r fixés ; fréquences vraies pour les items et l'évaluation.

Usage : OMP_NUM_THREADS=1 python scripts/explo_kairos_pont_E1E3.py
"""
import itertools
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import explo_composant_E1E3_etape0 as E  # mondes, juge, réciprocité
import explo_kairos_E5_etape0 as K5      # gradient scalaire de référence
import explo_mecanisme_A_etape0 as A     # les 20 mondes

N = E.N_ATT
S = 2 * N                     # symbole (j, v) = 2j + v
N_INIT, EPISODES = 4, 20_000
ETA_W, PAS0, TAU, PLANCHER, RAFRAICHI = 0.005, 0.05, 20_000, 0.01, 50
CONFIGS = [(d, r, lam) for d, r in ((8, 1), (8, 2), (16, 2), (16, 4)) for lam in (1.0, 2.0)]
ORDRES = list(itertools.permutations(range(3)))
OUT = E.OUT.parent / "explo_kairos_pont_E1E3.json"


def rotation(a, b, angle, s):
    """a, b, s : (R,d) ; angle : (R,)."""
    bs, as_ = (b * s).sum(1, keepdims=True), (a * s).sum(1, keepdims=True)
    return s + np.sin(angle)[:, None] * (a * bs - b * as_) + (np.cos(angle) - 1)[:, None] * (a * as_ + b * bs)


def gradient(a, b, inten, surprise, s, Pi):
    """Gradient de -log(P + PLANCHER), P = r^T Pi r, en (a, b, intensité), par lot."""
    angle = surprise * inten
    r = rotation(a, b, angle, s)
    Pr = np.einsum("Rij,Rj->Ri", Pi, r)
    P = (r * Pr).sum(1)
    g = -2 * Pr / (P + PLANCHER)[:, None]
    point = lambda u, v: (u * v).sum(1, keepdims=True)
    bs, as_, ga, gb = point(b, s), point(a, s), point(g, a), point(g, b)
    sin, cos = np.sin(angle)[:, None], np.cos(angle)[:, None]
    d_angle = point(g, cos * (a * bs - b * as_) - sin * (a * as_ + b * bs))[:, 0]
    da = sin * (bs * g - gb * s) + (cos - 1) * (as_ * g + ga * s)
    db = sin * (ga * s - as_ * g) + (cos - 1) * (bs * g + gb * s)
    return da, db, d_angle * surprise


def base(a, b):
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b - (a * b).sum(1, keepdims=True) * a
    return a, b / np.linalg.norm(b, axis=1, keepdims=True)


def questions(Wv, lam, r):
    """Projecteurs (R,S,d,d) sur les r premières directions positives de W_(j,v) - lam W_(j,1-v)."""
    D = Wv - lam * Wv[:, np.arange(S) ^ 1]
    w, U = np.linalg.eigh(D)
    V = U[..., -r:] * (w[..., None, -r:] > 1e-6)
    return V @ np.swapaxes(V, -1, -2)


def apprend(M, d, r, lam):
    R = len(M) * N_INIT
    rng = np.random.default_rng([7, d, r, int(10 * lam)])
    flux = np.random.default_rng(12345)
    a, b = base(*rng.standard_normal((2, R * S, d)))
    a, b = a.reshape(R, S, d), b.reshape(R, S, d)
    inten = rng.uniform(0.1, 0.6, (R, S))
    Wv = np.zeros((R, S, d, d))
    psi0 = np.tile(np.eye(d)[0], (R, 1))
    Pi = questions(Wv, lam, r)
    run = np.arange(R)
    cdf = np.cumsum([m[1] for m in M], axis=1)
    k = 0
    for _ in range(EPISODES):
        tir = flux.random(len(M))
        x = np.repeat(E.X[np.minimum((cdf < tir[:, None]).sum(1), len(E.X) - 1)], N_INIT, axis=0)
        ordre = np.repeat(np.argsort(flux.random((len(M), N)), axis=1), N_INIT, axis=0)
        psi, avant = psi0, None
        for t in range(N):
            j = ordre[:, t]
            sym = 2 * j + x[run, j]
            Pc = Pi[run, sym]
            P = np.einsum("Ri,Rij,Rj->R", psi, Pc, psi)
            surprise = np.maximum(-np.log(P + PLANCHER), 0)
            if avant is not None:  # apprendre la rotation précédente (gradient à un pas)
                s_av, sur_av, psi_av = avant
                da, db, di = gradient(a[run, s_av], b[run, s_av], inten[run, s_av], sur_av, psi_av, Pc)
                pas = PAS0 / (1 + k / TAU)
                a[run, s_av], b[run, s_av] = base(a[run, s_av] - pas * da, b[run, s_av] - pas * db)
                inten[run, s_av] -= pas * di
            Wv[run, sym] += ETA_W * (psi[:, :, None] * psi[:, None, :] - Wv[run, sym])
            avant = (sym, surprise, psi)
            psi = rotation(a[run, sym], b[run, sym], surprise * inten[run, sym], psi)
            k += 1
            if k % RAFRAICHI == 0:
                Pi = questions(Wv, lam, r)
    return a, b, inten, Wv, questions(Wv, lam, r)


def mesure(a, b, inten, Wv, Pi, cibles, temoins, vrai):
    """Un apprentissage gelé (un monde, une initialisation)."""
    d = a.shape[1]
    psi0 = np.eye(d)[0]

    def etat(valeurs):
        psi = psi0
        for j, v in valeurs:
            s = 2 * j + v
            sur = max(-np.log(psi @ Pi[s] @ psi + PLANCHER), 0)
            psi = K5.rotation(a[s], b[s], sur * inten[s], psi)
        return psi

    cache = {}

    def etats(v):
        if v not in cache:
            cache[v] = [etat([v[i] for i in o]) for o in ORDRES]
        return cache[v]

    oui = [Pi[2 * j + 1] for j in range(N)]
    res, q1_vrai = {}, []
    for nom, liste in (("cible", cibles), ("temoin", temoins)):
        L, change = [], []
        for F, B, v in liste:
            lus = np.array([E.juge(oui, psi, F, B) for psi in etats(v)])  # f, p, conj, ordre, q
            f, p, conj, ordre, q = lus.mean(0)
            verdicts = lus[:, 2] > lus[:, 1] + 1e-12
            change.append(verdicts.any() and not verdicts.all())
            q1 = conj / f if f > p and f > 1e-12 else np.nan
            L.append((f, p, conj, ordre, lus[:, 4].max(), q1))
            if np.isfinite(q1):
                q1_vrai.append((q1, vrai[(E.X[:, F] == 1) & (E.X[:, B] == 1)].sum() / vrai[E.X[:, F] == 1].sum()))
        res[nom] = (np.array(L), np.mean(change))
    (c, ch_c), (t, ch_t) = res["cible"], res["temoin"]
    ecarts, sommes, ecarts_marge = [], [], []
    marge = E.X.T @ vrai
    for j in range(N):
        for trois in itertools.combinations([i for i in range(N) if i != j], 3):
            for vals in itertools.product([0, 1], repeat=3):
                v = tuple(zip(trois, vals))
                P1 = np.mean([psi @ Pi[2 * j + 1] @ psi for psi in etats(v)])
                P0 = np.mean([psi @ Pi[2 * j] @ psi for psi in etats(v)])
                verite = E.cond(vrai, j, v)
                ecarts.append(abs(P1 - verite))
                ecarts_marge.append(abs(marge[j] - verite))
                sommes.append(P1 + P0)
    q1v = np.array(q1_vrai) if q1_vrai else np.zeros((0, 2))
    ctx = sum(Wv) / S
    with np.errstate(invalid="ignore"):
        rec = E.reciprocite(oui, ctx)
    return {
        "calib": float(np.mean(ecarts)), "calib_marginale": float(np.mean(ecarts_marge)),
        "somme_oui_non": float(np.mean(sommes)),
        "E1_cible": float(np.mean(c[:, 2] > c[:, 1] + 1e-12)), "E1_temoin": float(np.mean(t[:, 2] <= t[:, 1] + 1e-12)),
        "F_dabord_cible": float(np.mean(c[:, 0] > c[:, 1])),
        "E2": float(np.median(c[:, 3])), "q": float(max(c[:, 4].max(), t[:, 4].max())),
        "E3": float(np.nanmedian(rec)),
        "ordre_change": float((ch_c + ch_t) / 2),
        "q1": float(q1v[:, 0].mean()) if len(q1v) else None,
        "q1_vrai": float(q1v[:, 1].mean()) if len(q1v) else None,
    }


def une_config(cfg):
    d, r, lam = cfg
    M = A.mondes()
    a, b, inten, Wv, Pi = apprend(M, d, r, lam)
    runs = []
    for w, (graine, vrai, c, t) in enumerate(M):
        for i in range(N_INIT):
            k = w * N_INIT + i
            res = mesure(a[k], b[k], inten[k], Wv[k], Pi[k], c, t, vrai)
            res.update(monde=graine, init=i)
            runs.append(res)
    return f"{d}|{r}|{lam}", runs


def controle_gradient():
    """TU : le gradient par lot redonne le gradient scalaire déjà vérifié."""
    rng = np.random.default_rng(1)
    a, b = base(*rng.standard_normal((2, 3, 8)))
    s = rng.standard_normal((3, 8))
    s /= np.linalg.norm(s, axis=1, keepdims=True)
    V = np.linalg.qr(rng.standard_normal((3, 8, 2)))[0]
    inten, sur = rng.uniform(0.1, 0.6, 3), rng.uniform(0.5, 3, 3)
    da, db, di = gradient(a, b, inten, sur, s, V @ np.swapaxes(V, 1, 2))
    for i in range(3):
        _, x, y, z = K5.perte_gradient(a[i], b[i], inten[i], sur[i], s[i], V[i])
        assert np.allclose(x, da[i]) and np.allclose(y, db[i]) and np.isclose(z, di[i]), "gradient par lot faux"
    print("gradient par lot vérifié", flush=True)


def main():
    controle_gradient()
    sorties, t0 = {}, time.time()
    with Pool(len(CONFIGS)) as pool:
        for cle, runs in pool.imap_unordered(une_config, CONFIGS):
            sorties[cle] = runs
            OUT.write_text(json.dumps(sorties))
            m = lambda n: np.mean([x[n] for x in runs])
            deux = sum(x["E1_cible"] >= 0.8 and x["E1_temoin"] >= 0.8 for x in runs)
            print(f"d|r|λ={cle} calib={m('calib'):.3f} (marginale {m('calib_marginale'):.3f}) oui+non={m('somme_oui_non'):.2f} "
                  f"E1={m('E1_cible'):.2f}/{m('E1_temoin'):.2f} E1 des deux côtés={deux}/{len(runs)} E2={m('E2'):.3f} "
                  f"E3={m('E3'):.3f} ordre={m('ordre_change'):.2f} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
