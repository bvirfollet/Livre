"""Mesures algébriques (§10.20) sur les mémoires calibrées du §10.18 : commutateurs, répétition, substitution.

INSTRUMENT. Mémoires réapprises à l'identique, avec points de reprise (diag_kairos_bptt.entraine).
Une relance ne refait pas les configurations déjà écrites.

Usage : OMP_NUM_THREADS=1 python -u scripts/diag_kairos_bptt_algebre.py
"""
import itertools
from multiprocessing import Pool

import numpy as np
import torch

import diag_kairos_bptt as B

E, N, S = B.E, B.N, B.S
CONFIGS = [(b, d, r) for d, r in ((8, 2), (16, 2), (16, 4)) for b in B.BRAS]  # configurations calibrées
PROCESSUS = 12
OUT = E.OUT.parent / "diag_kairos_bptt_algebre.json"


def une_config(cfg):
    bras, d, r = cfg
    mod, M, niveaux, _, _ = B.entraine(cfg)
    R = len(M) * B.N_INIT
    with torch.no_grad():
        etats, _ = mod()
        V = torch.linalg.qr(mod.V)[0].numpy()
        codes = mod.codes.numpy() if bras == "additif" else None
        if bras == "complete":
            G = (mod.M - mod.M.transpose(-1, -2)).numpy()
            Ex = torch.matrix_exp(mod.M - mod.M.transpose(-1, -2)).numpy()
        if bras.startswith("plan"):
            a, b = (t.numpy() for t in B.orthonorme_plan(mod.a, mod.b))
            inten = mod.inten.numpy()
            J = a[..., :, None] * b[..., None, :] - b[..., :, None] * a[..., None, :]
            G = inten[..., None, None] * (-J)      # générateur par unité d'angle (signe sans effet sur les normes)
    Pi = V @ np.swapaxes(V, -1, -2)                  # (R, N, d, d)
    etats3 = etats[3].numpy()
    groupes = {}
    for n, c in enumerate(niveaux[3]):
        groupes.setdefault(tuple(sorted(c)), []).append(n)
    psi0 = np.eye(d)[0]

    def suite(k, syms):
        """État après une suite de symboles (2j + v), répétitions comprises, et réponses P(j = 1)."""
        psi, somme, surprises = psi0, np.zeros(d), []
        for s in syms:
            if bras == "additif":
                somme = somme + codes[k, s]
                psi = somme / np.linalg.norm(somme)
                continue
            if bras == "complete":
                psi = Ex[k, s] @ psi
                continue
            angle = inten[k, s]
            if bras == "plan_surprise":
                p1 = np.clip(psi @ Pi[k, s // 2] @ psi, 0, 1)
                sur = max(-np.log((p1 if s % 2 else 1 - p1) + B.PLANCHER), 0)
                surprises.append(sur)
                angle = angle * sur
            av, bv = a[k, s], b[k, s]
            bs, as_ = bv @ psi, av @ psi
            psi = psi + np.sin(angle) * (av * bs - bv * as_) + (np.cos(angle) - 1) * (av * as_ + bv * bs)
        return psi, np.einsum("i,jil,l->j", psi, Pi[k], psi), surprises

    # contrôle : la composition pas à pas redonne les états appris
    c = niveaux[3][0]
    assert np.allclose(suite(0, [2 * j + v for j, v in c])[0], etats3[0, 0]), "composition infidèle"

    paires = [(x, y) for x, y in itertools.permutations(range(S), 2) if x // 2 != y // 2]
    runs = []
    for w, (graine, vrai, cibles, temoins) in enumerate(M):
        for i in range(B.N_INIT):
            k = w * B.N_INIT + i
            res = {"monde": graine, "init": i}

            # commutateurs des générateurs et effet de l'ordre de deux observations
            if bras != "additif":
                g = G[k]
                res["comm_A"] = float(np.mean([np.linalg.norm(g[x] @ g[y] - g[y] @ g[x])
                                               / (np.linalg.norm(g[x]) * np.linalg.norm(g[y])) for x, y in paires]))
            else:
                res["comm_A"] = 0.0
            ordre_etat, ordre_rep = [], []
            for x, y in paires:
                (s1, p1, _), (s2, p2, _) = suite(k, [x, y]), suite(k, [y, x])
                reste = [j for j in range(N) if j not in (x // 2, y // 2)]
                ordre_etat.append(np.linalg.norm(s1 - s2))
                ordre_rep.append(np.abs(p1[reste] - p2[reste]).mean())
            res["ordre_etat"], res["ordre_reponse"] = float(np.mean(ordre_etat)), float(np.mean(ordre_rep))

            # répétition d'une observation
            rep_etat, rep_rep, depl, ratio = [], [], [], []
            for x in range(S):
                (s1, p1, _), (s2, p2, sur) = suite(k, [x]), suite(k, [x, x])
                reste = [j for j in range(N) if j != x // 2]
                rep_etat.append(np.linalg.norm(s2 - s1))
                depl.append(np.linalg.norm(s1 - psi0))
                rep_rep.append(np.abs(p2[reste] - p1[reste]).mean())
                if sur and sur[0] > 1e-9:
                    ratio.append(sur[1] / sur[0])
            res["repetition_etat"], res["deplacement"] = float(np.mean(rep_etat)), float(np.mean(depl))
            res["repetition_reponse"] = float(np.mean(rep_rep))
            res["surprise_2_sur_1"] = float(np.mean(ratio)) if ratio else None

            # substitution : y remplacé par T, puis z, question sur le cinquième attribut
            avant, apres, rep, verite = [], [], [], []
            for y, T in itertools.combinations(range(S), 2):
                if y // 2 == T // 2:
                    continue
                sy, st = suite(k, [y])[0], suite(k, [T])[0]
                for z in range(S):
                    if z // 2 in (y // 2, T // 2):
                        continue
                    (s1, p1, _), (s2, p2, _) = suite(k, [y, z]), suite(k, [T, z])
                    for u in range(N):
                        if u in (y // 2, T // 2, z // 2):
                            continue
                        avant.append(np.linalg.norm(sy - st))
                        apres.append(np.linalg.norm(s1 - s2))
                        rep.append(p1[u] - p2[u])
                        verite.append(E.cond(vrai, u, ((y // 2, y % 2), (z // 2, z % 2)))
                                      - E.cond(vrai, u, ((T // 2, T % 2), (z // 2, z % 2))))
            avant, apres, rep, verite = map(np.array, (avant, apres, rep, verite))
            res["subst_etat_avant"], res["subst_etat_apres"] = float(avant.mean()), float(apres.mean())
            res["subst_isometrie_ecart"] = float(np.abs(apres - avant).mean())
            res["subst_reponse"], res["subst_verite"] = float(np.abs(rep).mean()), float(np.abs(verite).mean())
            res["subst_corr"] = float(np.corrcoef(rep, verite)[0, 1])
            proches = avant <= np.quantile(avant, 0.1)
            res["subst_reponse_etats_proches"] = float(np.abs(rep[proches]).mean())

            # questions : commutateurs, et lien avec les erreurs de conjonction
            res["comm_Pi"] = float(np.mean([np.linalg.norm(Pi[k, i_] @ Pi[k, j] - Pi[k, j] @ Pi[k, i_], 2)
                                            for i_, j in itertools.combinations(range(N), 2)]))
            for nom, liste in (("cible", cibles), ("temoin", temoins)):
                err, sans, hors_borne = [], [], 0
                for F, Bq, v in liste:
                    PF, PB = Pi[k, F], Pi[k, Bq]
                    norme = float(np.linalg.norm(PF @ PB - PB @ PF, 2))
                    lus = np.array([E.juge(list(Pi[k]), psi, F, Bq) for psi in etats3[k, groupes[tuple(sorted(v))]]])
                    (err if lus[:, 2].mean() > lus[:, 1].mean() + 1e-12 else sans).append(norme)
                    for psi, (f, p, conj, _, _) in zip(etats3[k, groupes[tuple(sorted(v))]], lus):
                        if f > p and conj > p + 1e-12:
                            y2 = E.n2(PB @ (psi - PF @ psi))
                            hors_borne += norme < y2 / (2 * np.sqrt(f * (1 - f))) - 1e-9
                res[f"comm_{nom}_erreur"] = float(np.mean(err)) if err else None
                res[f"comm_{nom}_sans"] = float(np.mean(sans)) if sans else None
                assert hors_borne == 0, "borne du §10.20 violée"
            runs.append(res)
    return f"{bras}|{d}|{r}", runs


def main():
    sorties = B.lit_json(OUT)
    taches = [t for t in CONFIGS if f"{t[0]}|{t[1]}|{t[2]}" not in sorties]
    print(f"{len(sorties)} déjà faites, {len(taches)} à faire", flush=True)
    if not taches:
        return
    with Pool(PROCESSUS) as pool:
        for cle, runs in pool.imap_unordered(une_config, taches):
            sorties[cle] = runs
            B.ecrit_json(OUT, sorties)
            print(f"FIN {cle}", flush=True)


if __name__ == "__main__":
    main()
