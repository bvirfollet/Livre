"""E1 des mémoires calibrées et gelées (§10.18), item par item, selon les classes du banc (§10.21).

INSTRUMENT, contrôle du banc : relit les points de reprise, ne réapprend rien, ne change ni la règle ni la lecture.

Usage : OMP_NUM_THREADS=1 python scripts/diag_kairos_bptt_E1_filtre.py
"""
from multiprocessing import Pool

import numpy as np
import torch

import diag_cibles_E1 as C
import diag_kairos_bptt as B
import diag_kairos_bptt_algebre as G

E = B.E
OUT = E.OUT.parent / "diag_kairos_bptt_E1_filtre.json"


def une_config(cfg):
    bras, d, r = cfg
    assert (B.MEMOIRES / f"{bras}_{d}_{r}.pt").exists(), "point de reprise absent"
    mod, M, niveaux, _, _ = B.entraine(cfg)
    with torch.no_grad():
        etats3 = mod()[0][3].numpy()
        V = torch.linalg.qr(mod.V)[0].numpy()
    groupes = {}
    for n, c in enumerate(niveaux[3]):
        groupes.setdefault(tuple(sorted(c)), []).append(n)
    runs = []
    for w, (graine, vrai, cibles, temoins) in enumerate(M):
        for i in range(B.N_INIT):
            k = w * B.N_INIT + i
            Pi = [V[k, j] @ V[k, j].T for j in range(B.N)]
            items = []
            for nom, liste in (("cible", cibles), ("temoin", temoins)):
                for F, Bq, v in liste:
                    lus = np.array([E.juge(Pi, psi, F, Bq) for psi in etats3[k, groupes[tuple(sorted(v))]]])
                    f, p, conj = lus.mean(0)[:3]
                    cl = C.classe(vrai, F, Bq, v)
                    items.append({"groupe": nom, "oubli": cl["oubli"], "representativite": cl["representativite"],
                                  "erreur": bool(conj > p + 1e-12),
                                  "erreur_oubli_modele": bool(f > p and f * cl["s"] > p + 1e-12)})
            runs.append({"monde": int(graine), "init": i, "items": items})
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

    classes = (("cibles", "cible", None), ("cibles oubli", "cible", True), ("cibles sans oubli", "cible", False),
               ("témoins", "temoin", None), ("témoins oubli", "temoin", True), ("témoins sans oubli", "temoin", False))
    print("\nPart des items en erreur de conjonction (modèle ; référence d'oubli entre parenthèses)")
    for cle, runs in sorted(sorties.items()):
        ligne = []
        for titre, g, o in classes:
            L = [x for r in runs for x in r["items"] if x["groupe"] == g and o in (None, x["oubli"])]
            ligne.append(f"{titre} {np.mean([x['erreur'] for x in L]):.2f} "
                         f"({np.mean([x['erreur_oubli_modele'] for x in L]):.2f})")
        lectures = tiennent = 0
        for r in runs:
            c = [x["erreur"] for x in r["items"] if x["groupe"] == "cible" and x["oubli"]]
            t = [x["erreur"] for x in r["items"] if x["groupe"] == "temoin" and not x["oubli"]]
            if len(c) >= 5 and len(t) >= 5:
                lectures += 1
                tiennent += np.mean(c) >= .8 and 1 - np.mean(t) >= .8
        print(f"{cle:22s} " + " ; ".join(ligne) + f" | E1 filtré : {tiennent}/{lectures}")


if __name__ == "__main__":
    main()
