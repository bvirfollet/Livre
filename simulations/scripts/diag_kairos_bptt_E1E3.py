"""Lecture de E1 à E3 et J sur les mémoires calibrées et gelées du diagnostic §10.18.

INSTRUMENT, PAS UN MODÈLE : les mémoires sont apprises par gradient de bout en bout (diag_kairos_bptt.py) ; la
conjonction n'entre dans aucune perte. Aucun réglage n'est choisi en regardant E1.

Usage : OMP_NUM_THREADS=1 python scripts/diag_kairos_bptt_E1E3.py
"""
import json
from multiprocessing import Pool

import numpy as np
import torch

import diag_kairos_bptt as B

E, N = B.E, B.N
OUT = E.OUT.parent / "diag_kairos_bptt_E1E3.json"
EPS = 1e-12


def mediane(x):
    return float(np.median(x)) if len(x) else None


def une_config(cfg):
    bras, d, r = cfg
    mod, M, niveaux, W, _ = B.entraine(cfg)
    with torch.no_grad():
        etats, probas = mod()
        V = torch.linalg.qr(mod.V)[0].numpy()
    p3 = probas[3].numpy()
    etats3 = etats[3].numpy()
    debut = 1 if bras == "additif" else 0
    # état rho = W : moyenne des contextes précédant une observation (§10.13), pondérée par leur probabilité
    ctx = 0
    for e, w in zip(etats[debut:], W[debut:]):
        masse = w.sum((2, 3))  # (R, n) : probabilité du contexte
        ctx = ctx + torch.einsum("Rn,Rni,Rnj->Rij", masse, e, e)
    ctx = (ctx / (len(W) - debut)).numpy()

    groupes = {}
    for n, c in enumerate(niveaux[3]):
        groupes.setdefault(tuple(sorted(c)), []).append(n)
    runs = []
    for w, (graine, vrai, cibles, temoins) in enumerate(M):
        for i in range(B.N_INIT):
            k = w * B.N_INIT + i
            Pi = [V[k, j] @ V[k, j].T for j in range(N)]
            calib = np.mean([abs(p3[k, ns, j].mean() - E.cond(vrai, j, v))
                             for v, ns in groupes.items() for j in set(range(N)) - {a for a, _ in v}])
            res = {"monde": graine, "init": i, "calib": float(calib)}
            for nom, liste in (("cible", cibles), ("temoin", temoins)):
                L = []
                for F, Bq, v in liste:
                    psis = etats3[k, groupes[tuple(sorted(v))]]
                    lus = np.array([E.juge(Pi, psi, F, Bq) for psi in psis])  # f, p, conj, ordre, q
                    f, p, conj, ordre, _ = lus.mean(0)
                    cos, marge = [], []
                    for psi in psis:
                        a = Pi[F] @ psi
                        u, z = Pi[Bq] @ a, Pi[Bq] @ (psi - a)
                        x, y = np.linalg.norm(u), np.linalg.norm(z)
                        if x > 1e-9 and y > 1e-9:
                            cos.append(u @ z / (x * y))
                            marge.append(u @ z / (x * y) + y / (2 * x))  # négatif : interférence suffisante
                    q1 = np.mean([E.n2(Pi[Bq] @ (Pi[F] @ psi)) / max(E.n2(Pi[F] @ psi), 1e-12) for psi in psis])
                    s_vrai = vrai[(E.X[:, F] == 1) & (E.X[:, Bq] == 1)].sum() / vrai[E.X[:, F] == 1].sum()
                    f_v, p_v = E.cond(vrai, F, v), E.cond(vrai, Bq, v)
                    q1_bayes = E.cond(vrai * (E.X[:, F] == 1), Bq, v)  # P(B | F, v)
                    erreur = conj > p + EPS
                    L.append({"erreur": erreur, "sans_ordre": erreur and ordre < 0.05, "ordre": ordre,
                              "q": lus[:, 4].max(), "q1": q1, "q1_bayes": q1_bayes, "q1_oubli": s_vrai,
                              "erreur_oubli": bool(f > p and f * s_vrai > p + EPS), "F_dabord": f > p,
                              "cos": np.mean(cos) if cos else np.nan, "cos_sous_seuil": np.mean([m < 0 for m in marge]) if marge else 0,
                              "f": f, "p": p, "f_vrai": f_v, "p_vrai": p_v})
                m = lambda n: float(np.nanmean([x[n] for x in L]))
                res[nom] = {n: m(n) for n in ("erreur", "erreur_oubli", "F_dabord", "q1", "q1_bayes", "q1_oubli",
                                              "cos", "cos_sous_seuil", "f", "p", "f_vrai", "p_vrai")}
                res[nom].update(ordre=mediane([x["ordre"] for x in L]), q_max=float(max(x["q"] for x in L)),
                                erreurs=int(sum(x["erreur"] for x in L)), sans_ordre=int(sum(x["sans_ordre"] for x in L)))
            res["E1_cible"] = res["cible"]["erreur"]
            res["E1_temoin"] = 1 - res["temoin"]["erreur"]
            res["E2"] = res["cible"]["ordre"]
            res["E3"] = float(np.median(E.reciprocite(Pi, ctx[k])))
            runs.append(res)
    return f"{bras}|{d}|{r}", runs


def main():
    taches = [(b, d, r) for d, r in B.TAILLES for b in B.BRAS]
    reference = json.loads(B.OUT.read_text())
    sorties = B.lit_json(OUT)  # les configurations déjà lues ne sont pas refaites
    for cle in sorties:
        print(f"déjà faite : {cle}", flush=True)
    taches = [t for t in taches if f"{t[0]}|{t[1]}|{t[2]}" not in sorties]
    if not taches:
        return
    with Pool(len(taches)) as pool:
        for cle, runs in pool.imap_unordered(une_config, taches):
            sorties[cle] = runs
            B.ecrit_json(OUT, sorties)
            ecart = max(abs(a["calib"] - b["calib"]) for a, b in zip(runs, reference[cle]["runs"]))
            print(f"FIN {cle} (écart de calibration avec le §10.18 : {ecart:.2e})", flush=True)


if __name__ == "__main__":
    main()
