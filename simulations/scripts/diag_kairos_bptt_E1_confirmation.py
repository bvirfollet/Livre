"""E1 sur la révision des items (§10.22, validée et figée avant essai), mémoires gelées du §10.18.

INSTRUMENT : relit les points de reprise, ne réapprend rien, ne change ni modèle ni mémoire.

Items (v = valeurs des trois autres attributs) :
  cible  : P(v|F) >= 1,5 P(v), P(v|B) <= P(v)/1,5, P(F|v) > P(B|v)
  témoin : P(v|F) <= P(v),     P(v|B) <= P(v)/1,5
Monde retenu : au moins 10 cibles et 10 témoins.

Lectures (« F et B » jugé plus probable que B) :
  confirmation (modèle) : c > g ; c = P(F|B) lu sur psi_v (B d'abord, moyenne sur les 6 ordres), g = P(F|B) lu sur W
  référence exacte      : P(F|B,v) > P(F|B), fréquences vraies
  projective (contrôle) : ancienne lecture, conj > p

Usage : OMP_NUM_THREADS=1 python scripts/diag_kairos_bptt_E1_confirmation.py
"""
import itertools
from multiprocessing import Pool

import numpy as np
import torch

import diag_kairos_bptt as B
import diag_kairos_bptt_algebre as G

E, N = B.E, B.N
OUT = E.OUT.parent / "diag_kairos_bptt_E1_confirmation.json"
KAPPA, EPS = 1.5, 1e-12


def proba(vrai, valeurs):
    m = np.ones(len(E.X), bool)
    for a, val in valeurs:
        m &= E.X[:, a] == val
    return vrai[m].sum() / vrai.sum()


def items_revises(vrai):
    cibles, temoins = [], []
    for F, Bq in E.PAIRS:
        reste = [a for a in range(N) if a not in (F, Bq)]
        for vals in itertools.product([0, 1], repeat=len(reste)):
            v = tuple(zip(reste, vals))
            pf, pb = E.cond(vrai, F, v), E.cond(vrai, Bq, v)
            rf = pf / proba(vrai, ((F, 1),))  # = P(v|F) / P(v)
            rb = pb / proba(vrai, ((Bq, 1),))
            if rb > 1 / KAPPA + EPS:
                continue
            if rf >= KAPPA - EPS and pf > pb:
                cibles.append((F, Bq, v))
            elif rf <= 1 + EPS:
                temoins.append((F, Bq, v))
    return cibles, temoins


def reference(vrai, F, Bq, v):
    c = proba(vrai, v + ((F, 1), (Bq, 1))) / proba(vrai, v + ((Bq, 1),))
    g = proba(vrai, ((F, 1), (Bq, 1))) / proba(vrai, ((Bq, 1),))
    return float(c), float(g)


def une_config(cfg):
    bras, d, r = cfg
    assert (B.MEMOIRES / f"{bras}_{d}_{r}.pt").exists(), "point de reprise absent"
    mod, M, niveaux, W, _ = B.entraine(cfg)
    with torch.no_grad():
        etats, _ = mod()
        V = torch.linalg.qr(mod.V)[0].numpy()
    etats3 = etats[3].numpy()
    debut = 1 if bras == "additif" else 0
    ctx = 0  # état rho = W, comme au §10.19
    for e, w in zip(etats[debut:], W[debut:]):
        ctx = ctx + torch.einsum("Rn,Rni,Rnj->Rij", w.sum((2, 3)), e, e)
    ctx = (ctx / (len(W) - debut)).numpy()
    groupes = {}
    for n, c in enumerate(niveaux[3]):
        groupes.setdefault(tuple(sorted(c)), []).append(n)

    runs = []
    for w, (graine, vrai, _, _) in enumerate(M):
        cibles, temoins = items_revises(vrai)
        for i in range(B.N_INIT):
            k = w * B.N_INIT + i
            Pi = [V[k, j] @ V[k, j].T for j in range(N)]
            items = []
            for nom, liste in (("cible", cibles), ("temoin", temoins)):
                for F, Bq, v in liste:
                    psis = etats3[k, groupes[tuple(sorted(v))]]
                    c = np.mean([E.n2(Pi[F] @ (Pi[Bq] @ psi)) / max(E.n2(Pi[Bq] @ psi), EPS) for psi in psis])
                    mb = Pi[Bq] @ ctx[k] @ Pi[Bq]
                    g = np.trace(Pi[F] @ mb @ Pi[F]) / np.trace(mb)
                    lus = np.array([E.juge(Pi, psi, F, Bq) for psi in psis])  # f, p, conj, ordre, q
                    f, p, conj, ordre, _ = lus.mean(0)
                    cv, gv = reference(vrai, F, Bq, v)
                    items.append({"groupe": nom, "confirmation": bool(c > g + EPS), "reference": cv > gv + EPS,
                                  "projective": bool(conj > p + EPS), "c": float(c), "g": float(g), "c_vrai": cv,
                                  "g_vrai": gv, "ordre": float(ordre), "q": float(lus[:, 4].max())})
            runs.append({"monde": int(graine), "init": i, "n_cibles": len(cibles), "n_temoins": len(temoins),
                         "E3": float(np.median(E.reciprocite(Pi, ctx[k]))), "items": items})
    return f"{bras}|{d}|{r}", runs


def parts(items, lecture):
    """(part des cibles en erreur, part des témoins sans erreur)."""
    c = [x[lecture] for x in items if x["groupe"] == "cible"]
    t = [x[lecture] for x in items if x["groupe"] == "temoin"]
    return float(np.mean(c)), float(1 - np.mean(t))


def banc():
    """Effectifs et référence exacte, sans aucun modèle."""
    res = {}
    for graine in E.SEEDS:
        vrai, _ = E.monde(graine)
        c, t = items_revises(vrai)
        r = {"n_cibles": len(c), "n_temoins": len(t)}
        if len(c) >= 10 and len(t) >= 10:
            for nom, liste in (("cible", c), ("temoin", t)):
                e = [x > y + EPS for x, y in (reference(vrai, *it) for it in liste)]
                r[nom] = float(np.mean(e))
        res[int(graine)] = r
    return res


def main():
    R = banc()
    vingt = [int(m[0]) for m in B.A.mondes()]
    sorties = B.lit_json(OUT)
    sorties["banc"] = R
    B.ecrit_json(OUT, sorties)
    retenus = [s for s, r in R.items() if "cible" in r]
    print(f"BANC : mondes retenus {len(retenus)}/200", flush=True)
    for nom, liste in (("200 graines", retenus), ("20 mondes des mémoires", [s for s in vingt if s in retenus])):
        nc = np.array([R[s]["n_cibles"] for s in liste])
        nt = np.array([R[s]["n_temoins"] for s in liste])
        ec = np.array([R[s]["cible"] for s in liste])
        st = np.array([1 - R[s]["temoin"] for s in liste])
        print(f"  {nom} : {len(liste)} mondes ; cibles médiane {np.median(nc):.0f}, témoins médiane {np.median(nt):.0f}")
        print(f"    référence exacte : cibles en erreur {np.average(ec, weights=nc):.2f}, témoins sans erreur "
              f"{np.average(st, weights=nt):.2f} ; mondes cibles>=0,8 : {(ec >= .8).sum()}, témoins>=0,8 : "
              f"{(st >= .8).sum()}, les deux : {((ec >= .8) & (st >= .8)).sum()}")

    taches = [t for t in G.CONFIGS if f"{t[0]}|{t[1]}|{t[2]}" not in sorties]
    if taches:
        with Pool(G.PROCESSUS) as pool:
            for cle, runs in pool.imap_unordered(une_config, taches):
                sorties[cle] = runs
                B.ecrit_json(OUT, sorties)
                print(f"FIN {cle}", flush=True)

    print("\nLectures monde×init retenues : cibles en erreur / témoins sans erreur / lectures tenant les deux")
    for cle, runs in sorted((k, v) for k, v in sorties.items() if k != "banc"):
        L = [r for r in runs if r["n_cibles"] >= 10 and r["n_temoins"] >= 10]
        ligne = []
        for lecture in ("confirmation", "reference", "projective"):
            P = np.array([parts(r["items"], lecture) for r in L])
            tous = parts([x for r in L for x in r["items"]], lecture)
            ok = (P[:, 0] >= .8) & (P[:, 1] >= .8)
            mondes = len({r["monde"] for r, o in zip(L, ok) if o})
            ligne.append(f"{lecture} {tous[0]:.2f}/{tous[1]:.2f} {ok.sum()}/{len(L)} ({mondes} mondes)")
        I = [x for r in L for x in r["items"]]
        cib = [np.median([x["ordre"] for x in r["items"] if x["groupe"] == "cible"]) for r in L]
        print(f"{cle:20s} " + " ; ".join(ligne))
        print(f"{'':20s} |c-c_vrai| {np.mean([abs(x['c'] - x['c_vrai']) for x in I]):.3f}  |g-g_vrai| "
              f"{np.mean([abs(x['g'] - x['g_vrai']) for x in I]):.3f}  accord avec la référence "
              f"{np.mean([x['confirmation'] == x['reference'] for x in I]):.2f}  E2 {np.median(cib):.3f}  "
              f"q max {max(x['q'] for x in I):.1e}  E3 {np.median([r['E3'] for r in L]):.3f}")


if __name__ == "__main__":
    main()
