"""Ecoute tronquee (consigne 24, avenant v19) : exactitude en fonction de la duree d'ecoute tau.
Etape 1 : apprentissage B4-eff complet (200 epoques, r=2, x1), memoire gelee ensuite.
Etape 2 : pour chaque tau (unites de T0), P_k sur [0, tau] SANS transitoire rejete ; le classifieur seul est
reappris (300 pas d'Adam, taux 0,05, lot complet, caracteristiques standardisees sur l'apprentissage tronque) ;
exactitude equilibree sur le test tronque.  Mesure principale : tau_50 = premier tau avec acc >= 0,50
(censure : 8).  Secondaire : aire normalisee sous la courbe.  Critere : V2 < V0L sur >= 22/30 graines, egalites exclues.
Choix d'implementation (non precises par la consigne) : jeu d'apprentissage = 50/classe (graine 100+s), test = 50/classe
(graine 300+s) comme B4-eff ; tau en unites de T0 (8 = essai complet) ; --shuffled : etape 1 ET etape 2 sur intervalles melanges.
"""
import argparse, json, math, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp_B4_efficacite as B

TAUS = [0.5, 1, 2, 3, 4, 6, 8]
LEVEL = 0.50


def cum_powers(a, G, f, steps):
    """P_k cumules (moyenne sur [0, n] sans transitoire rejete) aux indices `steps` : (len(steps), B, 4)."""
    Gc = G.to(B.CD)
    M = -B.GAMMA * torch.eye(4, dtype=B.CD) + B.LAM * (a @ Gc)
    E = torch.linalg.matrix_exp(M * B.DT)
    Fm = torch.linalg.solve(M, E - torch.eye(4, dtype=B.CD))
    ET, ft, GT = E.T, f.to(B.CD) @ Fm.T, Gc.T
    c = torch.zeros(f.shape[0], 4, dtype=B.CD)
    acc = torch.zeros(f.shape[0], 4, dtype=torch.float64)
    out, want = [], set(steps)
    for n, fn in enumerate(ft.unbind(1), start=1):
        c = c @ ET + fn
        acc = acc + (c @ GT).abs() ** 2
        if n in want:
            out.append(acc / n)
    return torch.stack(out)


def curve_for(P, d, G, seed, shuffled, n_per_class=50):
    steps = [int(round(t / B.DT)) for t in TAUS]
    ftr, ytr = B.make_dataset(n_per_class, 100 + seed, shuffled)
    fte, yte = B.make_dataset(50, 300 + seed, shuffled)
    a = B.build_a(P, d)
    with torch.no_grad():
        Ctr, Cte = cum_powers(a, G, ftr, steps), cum_powers(a, G, fte, steps)
    accs = []
    for i in range(len(TAUS)):
        mu, sd = Ctr[i].mean(0), Ctr[i].std(0) + 1e-12
        torch.manual_seed(seed)
        clf = torch.nn.Linear(4, 4)
        opt = torch.optim.Adam(clf.parameters(), lr=B.LR_CLF)
        xtr = ((Ctr[i] - mu) / sd).float()
        for _ in range(300):
            opt.zero_grad(); torch.nn.functional.cross_entropy(clf(xtr), ytr).backward(); opt.step()
        with torch.no_grad():
            accs.append(B.balanced_acc(clf(((Cte[i] - mu) / sd).float()), yte))
    return accs


def summarize(accs):
    hit = next((t for t, a in zip(TAUS, accs) if a >= LEVEL), None)
    # aire normalisee (palier gauche) sur [0, 8]
    tot, prev_t, prev_a = 0.0, 0.0, 0.0
    for t, a in zip(TAUS, accs):
        tot += (t - prev_t) * prev_a; prev_t, prev_a = t, a
    return {"tau50": hit if hit is not None else 8, "censored": hit is None, "auc": tot / TAUS[-1],
            "acc_final": accs[-1]}


def analyze(path):
    R = json.load(open(path))
    by = {}
    for r in R:
        by.setdefault(r["variant"], {})[r["seed"]] = r
    seeds = sorted(set.intersection(*[set(v) for v in by.values()]))
    from math import comb
    for a, b in [("V2", "V0L"), ("V2", "V0"), ("V0L", "V0")]:
        if a not in by or b not in by:
            continue
        w = sum(by[a][s]["tau50"] < by[b][s]["tau50"] for s in seeds)
        l = sum(by[a][s]["tau50"] > by[b][s]["tau50"] for s in seeds)
        n = w + l
        p = sum(comb(n, k) for k in range(w, n + 1)) / 2 ** n if n else float("nan")
        wa = sum(by[a][s]["auc"] > by[b][s]["auc"] for s in seeds)
        print(f"{a} contre {b} : tau50 plus petit {w}/{len(seeds)} (perdu {l}, egalites {len(seeds)-w-l}, p unilat. {p:.2g}) ; auc plus grande {wa}/{len(seeds)}")
    for v, d in by.items():
        ss = [d[s] for s in seeds]
        print(f"{v}: tau50 moyen {np.mean([r['tau50'] for r in ss]):.2f}, censures {sum(r['censored'] for r in ss)}, "
              f"acc(8) {np.mean([r['acc_final'] for r in ss]):.3f}, courbe moyenne {np.round(np.mean([r['acc_curve'] for r in ss],0),3).tolist()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["V2", "V0L", "V0"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[6000])
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--shuffled", action="store_true")
    ap.add_argument("--analyze", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.analyze:
        return analyze(args.analyze)
    torch.set_num_threads(1)
    G = B.load_gram(2.0)
    out = []
    for seed in args.seeds:
        for v in args.variants:
            t0 = time.time()
            res, P, d = B.run(v, seed, G, args.epochs, 50, 0.05, args.shuffled, return_state=True)
            accs = curve_for(P, d, G, seed, args.shuffled)
            r = {"variant": v, "seed": seed, "shuffled": args.shuffled, "acc_curve": accs, "taus": TAUS,
                 "acc_test_full_b4": res["acc_test"], "epochs_to_085_stable": res["epochs_to_085_stable"], **summarize(accs)}
            out.append(r)
            print(f"[{v} s={seed}] tau50={r['tau50']} acc={np.round(accs,2).tolist()} ({time.time()-t0:.0f}s)", flush=True)
            if args.out:
                json.dump(out, open(args.out, "w"))


if __name__ == "__main__":
    main()
