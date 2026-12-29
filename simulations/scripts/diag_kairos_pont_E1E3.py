"""Diagnostic de l'échec de calibration (§10.16) : les états, ou les questions tirées de W ?

Mêmes mémoires (graines identiques), états gelés ; seules les questions sont remplacées par des sous-espaces appris par
gradient sur le même flux (comme le mécanisme A). Instrument de diagnostic, hors modèle.

Usage : OMP_NUM_THREADS=1 python scripts/diag_kairos_pont_E1E3.py
"""
import itertools
import json
from multiprocessing import Pool

import numpy as np

import explo_kairos_pont_E1E3 as P

E, A, N = P.E, P.A, P.N
CONFIGS = [c for c in P.CONFIGS if c[2] == 1.0]
OUT = E.OUT.parent / "diag_kairos_pont_E1E3.json"
CLIP, ETA0 = 0.01, 0.03


def une_config(cfg):
    d, r, lam = cfg
    M = A.mondes()
    a, b, inten, _, Pi = P.apprend(M, d, r, lam)
    R = len(M) * P.N_INIT
    run = np.arange(R)
    rng = np.random.default_rng([11, d, r])
    flux = np.random.default_rng(999)
    V = np.linalg.qr(rng.standard_normal((R, N, d, r)))[0]
    cdf = np.cumsum([m[1] for m in M], axis=1)
    psi0 = np.tile(np.eye(d)[0], (R, 1))

    def tourne(psi, sym):
        p = np.einsum("Ri,Rij,Rj->R", psi, Pi[run, sym], psi)
        sur = np.maximum(-np.log(p + P.PLANCHER), 0)
        return P.rotation(a[run, sym], b[run, sym], sur * inten[run, sym], psi)

    k = 0
    for _ in range(P.EPISODES):
        tir = flux.random(len(M))
        x = np.repeat(E.X[np.minimum((cdf < tir[:, None]).sum(1), len(E.X) - 1)], P.N_INIT, axis=0)
        ordre = np.repeat(np.argsort(flux.random((len(M), N)), axis=1), P.N_INIT, axis=0)
        psi = psi0
        for t in range(N):
            j = ordre[:, t]
            y = x[run, j]
            Vj = V[run, j]
            c = np.einsum("Rdr,Rd->Rr", Vj, psi)
            pc = np.clip((c ** 2).sum(1), CLIP, 1 - CLIP)
            g = np.where(y == 1, -1 / pc, 1 / (1 - pc))
            eta = ETA0 / (1 + k / P.TAU)
            V[run, j] = A.orthonorme(Vj - eta * g[:, None, None] * psi[:, :, None] * c[:, None, :])
            psi = tourne(psi, 2 * j + y)
            k += 1

    # états de toutes les descriptions à 3 attributs, dans les six ordres
    desc = [tuple(zip(t, v)) for t in itertools.combinations(range(N), 3) for v in itertools.product([0, 1], repeat=3)]
    etats = []
    for v in desc:
        lus = []
        for o in P.ORDRES:
            psi = psi0
            for i in o:
                att, val = v[i]
                psi = tourne(psi, np.full(R, 2 * att + val))
            lus.append(psi)
        etats.append(lus)
    etats = np.array(etats)  # (descriptions, ordres, R, d)
    runs = []
    for w, (graine, vrai, _, _) in enumerate(M):
        for i in range(P.N_INIT):
            k = w * P.N_INIT + i
            ecarts, disp, ecart_etats = [], [], []
            for n, v in enumerate(desc):
                psis = etats[n, :, k]
                ecart_etats.append(1 - abs(np.mean(psis @ psis.T)))
                for j in set(range(N)) - {att for att, _ in v}:
                    p = ((psis @ V[k, j]) ** 2).sum(1)
                    ecarts.append(abs(p.mean() - E.cond(vrai, j, v)))
                    disp.append(p.std())
            runs.append({"monde": graine, "init": i, "calib_gradient": float(np.mean(ecarts)),
                         "dispersion_ordre": float(np.mean(disp)), "ecart_entre_ordres": float(np.mean(ecart_etats)),
                         "intensite": float(np.abs(inten[k]).mean())})
    return f"{d}|{r}|{lam}", runs


def main():
    sorties = {}
    with Pool(len(CONFIGS)) as pool:
        for cle, runs in pool.imap_unordered(une_config, CONFIGS):
            sorties[cle] = runs
            OUT.write_text(json.dumps(sorties))
            m = lambda n: np.mean([x[n] for x in runs])
            print(f"d|r|λ={cle} calib avec questions apprises={m('calib_gradient'):.3f} "
                  f"dispersion de p selon l'ordre={m('dispersion_ordre'):.3f} "
                  f"écart des états entre ordres={m('ecart_entre_ordres'):.2f}", flush=True)


if __name__ == "__main__":
    main()
