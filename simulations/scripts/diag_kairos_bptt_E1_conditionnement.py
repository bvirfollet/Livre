"""Diagnostic AJOUTÉ APRÈS les résultats du §10.23 : d'où vient l'erreur sur c = P(F | B, v) ?

Deux façons de supposer B dans les mêmes mémoires gelées, mêmes items, même règle c > g :
  projeter  : c = ||Pi_F Pi_B psi_v||^2 / ||Pi_B psi_v||^2, g sur W            (lecture du §10.22)
  observer  : c = ||Pi_F psi_{v, B=1}||^2, g = ||Pi_F psi_{B=1}||^2            (rotation apprise de B)
Les états après observation sont ceux que la perte du §10.18 calibre : c'est une borne de ce que la mémoire sait,
pas une lecture validée.

Usage : OMP_NUM_THREADS=1 python scripts/diag_kairos_bptt_E1_conditionnement.py
"""
import itertools
from multiprocessing import Pool

import numpy as np
import torch

import diag_kairos_bptt as B
import diag_kairos_bptt_algebre as G
import diag_kairos_bptt_E1_confirmation as C

E, N, EPS = B.E, B.N, C.EPS
OUT = E.OUT.parent / "diag_kairos_bptt_E1_conditionnement.json"


def une_config(cfg):
    bras, d, r = cfg
    assert (B.MEMOIRES / f"{bras}_{d}_{r}.pt").exists(), "point de reprise absent"
    mod, M, niveaux, _, _ = B.entraine(cfg)
    with torch.no_grad():
        etats = [e.numpy() for e in mod()[0]]
        V = torch.linalg.qr(mod.V)[0].numpy()
    groupes = [{}, {}, {}, {}, {}]
    for k_ in (1, 4):
        for n, c in enumerate(niveaux[k_]):
            groupes[k_].setdefault(tuple(sorted(c)), []).append(n)
    lus = C.B.lit_json(C.OUT)[f"{bras}|{d}|{r}"]
    runs = []
    for w, (graine, vrai, _, _) in enumerate(M):
        cibles, temoins = C.items_revises(vrai)
        for i in range(B.N_INIT):
            k = w * B.N_INIT + i
            Pi = [V[k, j] @ V[k, j].T for j in range(N)]
            items = []
            proj = lus[k]["items"]
            for (nom, F, Bq, v), p in zip([("cible", *x) for x in cibles] + [("temoin", *x) for x in temoins], proj):
                assert p["groupe"] == nom
                c = np.mean([E.n2(Pi[F] @ etats[4][k, n]) for n in groupes[4][tuple(sorted(v + ((Bq, 1),)))]])
                g = E.n2(Pi[F] @ etats[1][k, groupes[1][((Bq, 1),)][0]])
                items.append({"groupe": nom, "observer": bool(c > g + EPS), "reference": p["reference"],
                              "projeter": p["confirmation"], "ec_observer": float(abs(c - p["c_vrai"])),
                              "eg_observer": float(abs(g - p["g_vrai"])), "ec_projeter": abs(p["c"] - p["c_vrai"])})
            runs.append({"monde": int(graine), "init": i, "n_cibles": len(cibles), "n_temoins": len(temoins),
                         "items": items})
    return f"{bras}|{d}|{r}", runs


def main():
    sorties = B.lit_json(OUT)
    taches = [t for t in G.CONFIGS if f"{t[0]}|{t[1]}|{t[2]}" not in sorties]
    if taches:
        with Pool(G.PROCESSUS) as pool:
            for cle, runs in pool.imap_unordered(une_config, taches):
                sorties[cle] = runs
                B.ecrit_json(OUT, sorties)
                print(f"FIN {cle}", flush=True)
    for cle, runs in sorted(sorties.items()):
        L = [r for r in runs if r["n_cibles"] >= 10 and r["n_temoins"] >= 10]
        I = [x for r in L for x in r["items"]]
        P = np.array([C.parts(r["items"], "observer") for r in L])
        ok = (P[:, 0] >= .8) & (P[:, 1] >= .8)
        tous = C.parts(I, "observer")
        m = lambda n: np.mean([x[n] for x in I])
        print(f"{cle:20s} erreur sur c : projeter {m('ec_projeter'):.3f}, observer {m('ec_observer'):.3f} "
              f"(g {m('eg_observer'):.3f}) | observer {tous[0]:.2f}/{tous[1]:.2f}, {ok.sum()}/{len(L)} lectures "
              f"({len({r['monde'] for r, o in zip(L, ok) if o})} mondes) | accord avec la référence "
              f"{np.mean([x['observer'] == x['reference'] for x in I]):.2f}")


if __name__ == "__main__":
    main()
