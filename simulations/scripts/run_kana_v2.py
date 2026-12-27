"""Pilote du protocole K_ana v2 (docs/Protocole_K_ana_optimal_v2.md) : « calib » (9910-9912) puis « serie » (9200-9229)."""
import json
import sys
import time
from pathlib import Path
import numpy as np
import exp_kana_optimal as x

RES = Path(__file__).resolve().parent.parent / "docs" / "results"
CAL_FILE, SER_FILE = RES / "kana_optimal_v2_calibrage.json", RES / "kana_optimal_v2_serie.json"
CAL_SEEDS, SERIES_SEEDS = (9910, 9911, 9912), range(9200, 9230)
MARGIN, NEEDED = 0.05, 22
IMMEDIATE = len(x.C_GRID) - 1                                           # c = 100


def setup(seed):
    S = x.system(seed)
    psi, targets = x.battery(S["XI"], seed)
    H = float(np.mean([x.helstrom(psi[:, targets == a], psi[:, targets == b]) for a, b in x.PAIRS]))
    return S, psi, targets, H, 10 * S["tau"]


def quantum(S, psi, targets, T, c):
    P, N, cond = x.decide(S["H0"], S["XI"], psi, c / S["tau"], T)
    return dict(x.outcomes(P, N, targets), cond=cond)


def classical(S, psi, targets, T, c):
    P, N = x.classical_walk(S["H0"], S["XI"], psi, c / S["tau"], T, S["tau"])
    return x.outcomes(P, N, targets)


def calib():
    # 1. contrôle de marge, avant tout P(c) intermédiaire
    seeds = {}
    for seed in CAL_SEEDS:
        S, psi, targets, H, T = setup(seed)
        imm = quantum(S, psi, targets, T, x.C_GRID[IMMEDIATE])["juste"]
        seeds[seed] = dict(helstrom=H, immediat=imm, marge=H - imm)
        print(f"graine {seed} : H={H:.4f} P(100)={imm:.4f} marge={H - imm:.4f}", flush=True)
    out = dict(marge=seeds, marge_ok=all(v["marge"] >= MARGIN for v in seeds.values()))
    if out["marge_ok"]:
        # 2. c* quantique et classique
        curves = {"quantique": [], "classique": []}
        for seed in CAL_SEEDS:
            S, psi, targets, _, T = setup(seed)
            curves["quantique"].append([quantum(S, psi, targets, T, c)["juste"] for c in x.C_GRID])
            curves["classique"].append([classical(S, psi, targets, T, c)["juste"] for c in x.C_GRID])
            print(f"graine {seed} : courbes faites", flush=True)
        for name, v in curves.items():
            i = int(np.argmax(np.mean(v, 0)))
            out[f"i_{name}"], out[f"c_{name}"] = i, float(x.C_GRID[i])
            out[f"courbe_{name}"] = np.mean(v, 0).tolist()
            print(f"c* {name} = {x.C_GRID[i]:.3g}  P={np.mean(v, 0)[i]:.4f}", flush=True)
    else:
        print("ARRÊT : marge insuffisante, C1 impossible ou presque.")
    CAL_FILE.write_text(json.dumps(out, indent=1))


def verdict(rows, i_q, i_c):
    """Nombre de graines qui satisfont chaque critère (§6) sur un tableau de résultats par graine."""
    counts = dict(C1=0, C3=0, C4=0, veto=0)
    for r in rows:
        q = [v["juste"] for v in r["quantique"]]
        counts["C1"] += q[i_q] - q[IMMEDIATE] >= MARGIN
        counts["C3"] += q[i_q] - r["classique"][i_c]["juste"] >= MARGIN
        counts["C4"] += max(q) - q[i_q] <= 0.02
        counts["veto"] += r["quantique"][i_q]["juste_A"] >= r["quantique"][IMMEDIATE]["juste_A"] - MARGIN
    return {k: dict(graines=int(n), atteint=bool(n >= NEEDED)) for k, n in counts.items()}


def serie():
    cal = json.loads(CAL_FILE.read_text())
    assert cal["marge_ok"]
    i_q, i_c = cal["i_quantique"], cal["i_classique"]
    rows, t0 = [], time.time()
    for n, seed in enumerate(SERIES_SEEDS, 1):
        S, psi, targets, H, T = setup(seed)
        desc = x.descent(S, psi)
        right = desc == targets
        rows.append(dict(seed=seed, helstrom=H, indicateurs=x.indicators(S), tau=S["tau"],
                         quantique=[quantum(S, psi, targets, T, c) for c in x.C_GRID],
                         classique=[classical(S, psi, targets, T, c) for c in x.C_GRID],
                         descente=dict(juste=float(right.mean()), juste_A=float(right[targets < 6].mean()),
                                       juste_Ap=float(right[targets >= 6].mean()),
                                       non_resolue=float((desc < 0).mean()))))
        r = rows[-1]
        print(f"[{n}/30] graine {seed} P(c*)={r['quantique'][i_q]['juste']:.3f} "
              f"P(100)={r['quantique'][IMMEDIATE]['juste']:.3f} H={H:.3f} ({time.time() - t0:.0f} s)", flush=True)
    SER_FILE.write_text(json.dumps(dict(c_grid=x.C_GRID.tolist(), calibrage=cal,
                                        verdict=verdict(rows, i_q, i_c), graines=rows), indent=1))
    mean = lambda f: float(np.mean([f(r) for r in rows]))
    for name, f in [("H", lambda r: r["helstrom"]), ("P(c*)", lambda r: r["quantique"][i_q]["juste"]),
                    ("P(100)", lambda r: r["quantique"][IMMEDIATE]["juste"]),
                    ("classique à c*", lambda r: r["classique"][i_c]["juste"]),
                    ("descente", lambda r: r["descente"]["juste"])]:
        print(f"{name:16s} {mean(f):.4f}")
    print(verdict(rows, i_q, i_c))


if __name__ == "__main__":
    {"calib": calib, "serie": serie}[sys.argv[1]]()
