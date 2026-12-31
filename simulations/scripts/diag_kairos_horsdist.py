"""R_B hors apprentissage (§10.25) : mémoires neuves, contextes de 4 valeurs retirés de la perte.

INSTRUMENT, exploratoire. Régimes : « partiel » (20 ensembles sur 80 retirés par monde), « total » (tous).
Tout est enregistré et reprenable (points de reprise toutes les 100 itérations).

Usage : OMP_NUM_THREADS=1 python -u scripts/diag_kairos_horsdist.py
"""
import itertools
from multiprocessing import Pool

import numpy as np
import torch

import diag_kairos_bptt as B
import diag_kairos_bptt_algebre as G
import diag_kairos_bptt_E1_confirmation as C

E, N, EPS = B.E, B.N, C.EPS
OUT = E.OUT.parent / "diag_kairos_horsdist.json"
REGIMES = ("partiel", "total")
N_INIT, N_RETIRES, PROCESSUS = 2, 20, 12
QUADRUPLETS = [tuple(zip(att, val)) for att in itertools.combinations(range(N), 4)
               for val in itertools.product([0, 1], repeat=4)]
POIDS_COMPLETS = B.poids


def mondes_neufs():
    utilises = UTILISES
    out = []
    for graine in E.SEEDS:
        vrai, _ = E.monde(graine)
        c, t = C.items_revises(vrai)
        if graine not in utilises and len(c) >= 10 and len(t) >= 10:
            out.append((graine, vrai / vrai.sum(), c, t))
    return out


UTILISES = {int(m[0]) for m in B.A.mondes()}


def retires(graine, regime):
    if regime == "total":
        return set(QUADRUPLETS)
    idx = np.random.default_rng(10_000 + graine).choice(len(QUADRUPLETS), N_RETIRES, replace=False)
    return {QUADRUPLETS[i] for i in idx}


def maxent(vrai, caches):
    """Maximum d'entropie sur ce que la perte montre : marges d'ordre 4, et cases des ensembles non retirés."""
    contraintes = []
    for q in QUADRUPLETS:
        m = np.all([E.X[:, a] == val for a, val in q], axis=0)
        cases = np.flatnonzero(m)
        contraintes.append((cases, vrai[cases].sum()))
        if q not in caches:
            contraintes += [(np.array([i]), vrai[i]) for i in cases]
    p = np.full(len(E.X), 1 / len(E.X))
    for _ in range(5000):
        avant = p.copy()
        for cases, cible in contraintes:
            p[cases] *= cible / p[cases].sum()
        if np.abs(p - avant).max() < 1e-12:
            break
    return p


def une_config(tache):
    regime, bras, d, r = tache
    M = mondes_neufs()
    par_vrai = {m[1].tobytes(): m[0] for m in M}

    def poids_tronques(niveaux, vrai):
        W = POIDS_COMPLETS(niveaux, vrai)
        caches = retires(par_vrai[vrai.tobytes()], regime)
        for n, c in enumerate(niveaux[4]):
            if tuple(sorted(c)) in caches:
                W[4][n] = 0
        return W

    B.A.mondes = lambda: M
    B.poids = poids_tronques
    B.N_INIT = N_INIT
    B.MEMOIRES = E.OUT.parent / f"memoires_kairos_horsdist_{regime}"
    mod, M, niveaux, W, histo = B.entraine((bras, d, r))
    with torch.no_grad():
        etats, _ = mod()
        V = torch.linalg.qr(mod.V)[0].numpy()
        debut = 1 if bras == "additif" else 0
        ctx = 0
        for e, w in zip(etats[debut:], W[debut:]):
            ctx = ctx + torch.einsum("Rn,Rni,Rnj->Rij", w.sum((2, 3)), e, e)
    ctx = ctx.numpy()  # seule la forme de W compte : g est un rapport de traces
    etats = [e.numpy() for e in etats]
    idx3 = {}
    for n, c in enumerate(niveaux[3]):
        idx3.setdefault(tuple(sorted(c)), []).append(n)
    idx4 = {c: n for n, c in enumerate(niveaux[4])}
    idx1 = {c: n for n, c in enumerate(niveaux[1])}

    runs = []
    for w, (graine, vrai, cibles, temoins) in enumerate(M):
        caches = retires(graine, regime)
        pme = maxent(vrai, caches)
        for i in range(N_INIT):
            k = w * N_INIT + i
            Pi = [V[k, j] @ V[k, j].T for j in range(N)]
            items = []
            for nom, liste in (("cible", cibles), ("temoin", temoins)):
                for F, Bq, v in liste:
                    b = ((Bq, 1),)
                    cv, gv = C.reference(vrai, F, Bq, v)
                    ci, gi = E.cond(vrai, F, v), C.proba(vrai, ((F, 1),))
                    cm, gm = C.reference(pme, F, Bq, v)
                    ordres = [niveaux[3][n] for n in idx3[tuple(sorted(v))]]
                    cr = np.mean([E.n2(Pi[F] @ etats[4][k, idx4[o + b]]) for o in ordres])
                    gr = E.n2(Pi[F] @ etats[1][k, idx1[b]])
                    cp = np.mean([E.n2(Pi[F] @ (Pi[Bq] @ psi)) / max(E.n2(Pi[Bq] @ psi), EPS)
                                  for psi in etats[3][k, idx3[tuple(sorted(v))]]])
                    mb = Pi[Bq] @ ctx[k] @ Pi[Bq]
                    gp = np.trace(Pi[F] @ mb @ Pi[F]) / np.trace(mb)
                    lect = {"reference": (cv, gv), "ignorer_B": (ci, gi), "maxent": (cm, gm),
                            "rotation": (cr, gr), "projection": (cp, gp)}
                    items.append({"groupe": nom, "retire": tuple(sorted(v + b)) in caches,
                                  **{n: [float(c), float(g)] for n, (c, g) in lect.items()}})
            runs.append({"monde": int(graine), "init": i, "items": items})
    return f"{regime}|{bras}|{d}|{r}", {"perte": histo[-1], "runs": runs}


def dit_oui(x):
    return x[0] > x[1] + EPS


def bilan(sorties):
    for cle, s in sorted(sorties.items()):
        I = [x for r in s["runs"] for x in r["items"]]
        print(f"\n{cle}  perte {s['perte']:.4f}")
        for titre, sous in (("retirés", [x for x in I if x["retire"]]), ("appris", [x for x in I if not x["retire"]])):
            if not sous:
                continue
            div = {g: [x for x in sous if x["groupe"] == g and dit_oui(x["reference"]) != dit_oui(x["ignorer_B"])]
                   for g in ("cible", "temoin")}
            print(f"  {titre} : {len(sous)} items, divergents {len(div['cible'])} cibles / {len(div['temoin'])} témoins")
            for lecture in ("rotation", "projection", "maxent", "ignorer_B"):
                err = np.mean([abs(x[lecture][0] - x["reference"][0]) for x in sous])
                acc = [np.mean([dit_oui(x[lecture]) == dit_oui(x["reference"]) for x in div[g]]) for g in ("cible", "temoin")]
                e1 = [np.mean([dit_oui(x[lecture]) == (g == "cible") for x in sous if x["groupe"] == g])
                      for g in ("cible", "temoin")]
                print(f"    {lecture:10s} erreur c {err:.3f} | divergents {acc[0]:.2f} / {acc[1]:.2f} "
                      f"| (E1 brut {e1[0]:.2f} / {e1[1]:.2f})")


def main():
    sorties = B.lit_json(OUT)
    taches = [(g, *c) for g in REGIMES for c in G.CONFIGS]
    taches = [t for t in taches if "|".join(map(str, t)) not in sorties]
    print(f"{len(sorties)} déjà faites, {len(taches)} à faire ; {len(mondes_neufs())} mondes neufs", flush=True)
    if taches:
        with Pool(PROCESSUS, maxtasksperchild=1) as pool:
            for cle, res in pool.imap_unordered(une_config, taches):
                sorties[cle] = res
                B.ecrit_json(OUT, sorties)
                print(f"FIN {cle}", flush=True)
    bilan(sorties)


if __name__ == "__main__":
    main()
