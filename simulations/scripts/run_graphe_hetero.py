"""Pilote du test de composant graphe : « calib » (9930-9932) puis « serie » (9400-9429)."""
import json
import sys
import time
from pathlib import Path
import numpy as np
import exp_graphe_hetero as g

RES = Path(__file__).resolve().parent.parent / "docs" / "results"
CAL_FILE, SER_FILE = RES / "graphe_hetero_calibrage.json", RES / "graphe_hetero_serie.json"
CAL_SEEDS, SERIES_SEEDS = (9930, 9931, 9932), range(9400, 9430)
MARGIN, NEEDED = 0.10, 22
H1_MAX, H2_MIN = 0.10, 0.05


def cell(w, seed, family, sigma):
    idx, q = g.cues(w["X"], seed, family, sigma)
    z2 = g.overlaps(w["X"], q)
    return idx, z2, g.bayes(w, z2, sigma, idx)


def calib():
    # 1. contrôle de marge, avant tout choix de β
    margin = {}
    for seed in CAL_SEEDS:
        w = g.world(seed, "voisins")
        _, z2, B = cell(w, seed, "voisins", 6.0)
        margin[seed] = g.tv(g.read(w, g.alpha_hard(z2)), B)
        print(f"graine {seed} : TV(D,B) voisins sigma=6 = {margin[seed]:.4f}", flush=True)
    out = dict(marge=margin, marge_ok=all(v >= MARGIN for v in margin.values()))
    if out["marge_ok"]:
        out["beta"] = {}
        for family in g.FAMILIES:
            for sigma in g.SIGMAS:
                curves = []
                for seed in CAL_SEEDS:
                    w = g.world(seed, family)
                    _, z2, B = cell(w, seed, family, sigma)
                    curves.append([g.tv(g.read(w, g.alpha_soft(z2, b)), B) for b in g.BETAS])
                mean = np.mean(curves, 0)
                i = int(np.argmin(mean))
                out["beta"][f"{family}/{sigma:g}"] = float(g.BETAS[i])
                print(f"{family} sigma={sigma:g} : beta={g.BETAS[i]:.4g}  TV(S,B)={mean[i]:.4f}", flush=True)
    else:
        print("ARRÊT : marge insuffisante, H2 impossible ou presque. La série n'est pas lancée.")
    CAL_FILE.write_text(json.dumps(out, indent=1))


def evaluate(seed, family, sigma, beta, n_states=g.S):
    w = g.world(seed, family, n_states)
    idx, z2, B = cell(w, seed, family, sigma)
    a_s, a_d = g.alpha_soft(z2, beta), g.alpha_hard(z2)
    S, D, T = g.read(w, a_s), g.read(w, a_d), g.table(w, a_s)
    return dict(tv_SB=g.tv(S, B), tv_DB=g.tv(D, B), tv_TB=g.tv(T, B), tv_TS=g.tv(T, S),
                rares_S=g.rare_found(S, w["P"], idx), rares_D=g.rare_found(D, w["P"], idx), cond=w["cond"])


def verdict(rows):
    h1 = sum(r["separes/1"]["tv_SB"] <= H1_MAX for r in rows)
    h2 = sum(r["voisins/6"]["tv_DB"] - r["voisins/6"]["tv_SB"] >= H2_MIN for r in rows)
    return {k: dict(graines=int(n), atteint=bool(n >= NEEDED)) for k, n in (("H1", h1), ("H2", h2))}


def serie():
    cal = json.loads(CAL_FILE.read_text())
    assert cal["marge_ok"]
    beta = cal["beta"]
    rows, t0 = [], time.time()
    for n, seed in enumerate(SERIES_SEEDS, 1):
        row = dict(seed=seed)
        for family in g.FAMILIES:
            for sigma in g.SIGMAS:
                row[f"{family}/{sigma:g}"] = evaluate(seed, family, sigma, beta[f"{family}/{sigma:g}"])
            w = g.world(seed, family)
            row[f"{family}/multi"] = dict(g.multi_step(w), **g.backward(w))
            for load in (100, 200):
                for sigma in (1.0, 6.0):
                    row[f"{family}/charge{load}/{sigma:g}"] = evaluate(seed, family, sigma,
                                                                      beta[f"{family}/{sigma:g}"], load)
        rows.append(row)
        if n % 5 == 0:
            print(f"{n}/{len(SERIES_SEEDS)} graines ({time.time() - t0:.0f} s)", flush=True)
    summary = {}
    for key in (k for k in rows[0] if k != "seed"):
        summary[key] = {}
        for name in rows[0][key]:
            vals = [r[key][name] for r in rows if r[key][name] is not None]
            summary[key][name] = float(np.mean(vals)) if vals else None
    out = dict(verdict=verdict(rows), moyennes=summary, graines=rows)
    SER_FILE.write_text(json.dumps(out, indent=1))
    print(json.dumps(out["verdict"]))
    for key, v in summary.items():
        print(key, " ".join(f"{k}={x:.4f}" for k, x in v.items() if x is not None))


if __name__ == "__main__":
    {"calib": calib, "serie": serie}[sys.argv[1]]()
