"""Diagnostics descriptifs de l'étude H0 (§8, ajoutés après lecture du volet F) : hors critères.

Pente : pour c grand, P(c) = P(inf) + a / c + O(1/c^2). a > 0 garantit un maximum à c fini (P -> 0 quand c -> 0),
sans rien dire de sa hauteur. Le calcul se fait dans le sous-espace des motifs (8 dimensions), horizon infini.
Commutateur : ||[H0, |xi><xi|]|| = ||H0 xi - <xi|H0|xi> xi||, rapporté en unités de 1/tau.
"""
import json
import sys
from pathlib import Path
import numpy as np
from scipy.linalg import solve_continuous_lyapunov

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_etude_h0 as h
import exp_kana_optimal as x

RES = Path(__file__).resolve().parent.parent / "docs" / "results"


def slope(S, cues):
    """Retourne (P_inf, a) avec P(c) = P_inf + a / c, moyenne équilibrée des quatre groupes."""
    E, XI = S["EL"], S["XI"]
    k = E.conj().T @ XI                                                 # motifs, base de Löwdin
    h0 = E.conj().T @ S["H0"] @ E
    M = -0.5 * k @ k.conj().T
    p_inf, a = [], []
    for g in x.GROUPS:
        psi = E.conj().T @ cues["comp"][:, cues["labels"] == g]
        rho = psi @ psi.conj().T
        X0 = solve_continuous_lyapunov(M.conj().T, -np.outer(k[:, g], k[:, g].conj()))
        dX = solve_continuous_lyapunov(M.conj().T, -1j * (h0 @ X0 - X0 @ h0))
        p_inf.append(np.real(np.trace(X0 @ rho)))
        a.append(np.real(np.trace(dX @ rho)) * S["tau"])                # K = c / tau
    return float(np.mean(p_inf)), float(np.mean(a))


def commutators(S):
    XI, H0 = S["XI"], S["H0"]
    HX = H0 @ XI
    res = HX - XI * np.sum(XI.conj() * HX, 0)
    n = np.linalg.norm(res, axis=0) * S["tau"]
    return float(n.mean()), float(n.max())


def bump(S, cues, p_inf):
    """Hauteur et position du maximum de P(c) - P(inf) pour c de 100 à 100 000."""
    grid = np.logspace(2, 5, 31)
    values = [h.quantum(S, cues, c)["juste"] - p_inf for c in grid]
    i = int(np.argmax(values))
    return float(values[i]), float(grid[i])


def diagnostics(S, cues):
    p_inf, a = slope(S, cues)
    mean, top = commutators(S)
    out = dict(P_inf=p_inf, pente=a, commutateur_moy=mean, commutateur_max=top)
    if a > 0:
        out["bosse"], out["c_bosse"] = bump(S, cues, p_inf)
    return out


def volet_f():
    data = json.loads((RES / "etude_h0_volet_F.json").read_text())
    out = {}
    for family, block in data["familles"].items():
        rows = []
        for r in block["tirages"]:
            M, kappa, delta, sigma, perm, _ = h.draw(family, r["graine"])
            S = h.system(r["graine"], M, kappa, delta, perm)
            d = diagnostics(S, h.cue_set(S, r["graine"] + h.TEST_OFFSET, sigma))
            rows.append(dict(graine=r["graine"], kappa=kappa, **d))
        a = np.array([r["pente"] for r in rows])
        com = np.array([r["commutateur_moy"] for r in rows])
        bumps = [(r["bosse"], r["c_bosse"]) for r in rows if "bosse" in r]
        top = max(bumps)
        med = float(np.median([b for b, _ in bumps]))
        out[family] = dict(bosse_max=top[0], bosse_mediane=med, pente_positive=int((a > 0).sum()), pente_min=float(a.min()), pente_mediane=float(np.median(a)),
                           pente_max=float(a.max()), commutateur_median=float(np.median(com)), tirages=rows)
        print(f"{family} : a>0 {int((a > 0).sum())}/100, a [{a.min():+.4f} ; {np.median(a):+.4f} ; {a.max():+.4f}], "
              f"commutateur médian {np.median(com):.2f}, bosse au-dessus de P_inf : médiane {med:.1e}, "
              f"max {top[0]:.1e} (à c = {top[1]:.0f})", flush=True)
    (RES / "etude_h0_diag_F.json").write_text(json.dumps(out))


def volet_e():
    data = json.loads((RES / "etude_h0_volet_E.json").read_text())
    rows = []
    for r in data["recherches"]:
        S0, _ = h.base_system(r["graine"])
        hm = np.array(r["h_re"]) + 1j * np.array(r["h_im"])
        S = h.modified(S0, hm)
        test = h.cue_set(S0, r["graine"] + h.TEST_OFFSET, x.SIGMA)
        rows.append(dict(graine=r["graine"], relance=r["relance"], **diagnostics(S, test),
                         base=diagnostics(S0, test)))
        d = rows[-1]
        print(f"graine {r['graine']} c={r['c']:<4} a={d['pente']:+.3f} (plaque {d['base']['pente']:+.3f}) "
              f"commutateur={d['commutateur_moy']:.2f} P_inf={d['P_inf']:.3f} bosse={d.get('bosse', 0):.1e}", flush=True)
    (RES / "etude_h0_diag_E.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    {"F": volet_f, "E": volet_e}[sys.argv[1]]()
