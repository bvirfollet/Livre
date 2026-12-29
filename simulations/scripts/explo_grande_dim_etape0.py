"""Étape 0 exploratoire : transport unitaire e^(-iH0 t) contre diffusif e^(-H0 t), grande dimension.

Calcul exact (diagonalisation), graines jetables, aucun seuil.
Fiche : docs/brouillons/Fiche_entree_grande_dimension.md.
"""
import json
import time
from pathlib import Path

import numpy as np

DIMS = (128, 256, 1024)
KAPPAS = (0.05, 0.2, 1.0)
SEEDS = (1, 2, 3, 4, 5)
BETA, SIGMA, N_CUES = 0.2, 0.3, 20
T_GRID = np.logspace(-2, 1, 25)                  # en unités de tau (grille de la fiche)
T_LONG = np.array([30.0, 100.0, 300.0, 1000.0])  # hors grille, descriptif
TIE = 1e-9
OUT = Path(__file__).resolve().parent.parent / "docs" / "results" / "explo_grande_dim_etape0.json"


def watts_strogatz(n, k, p, rng):
    adj = np.zeros((n, n), dtype=bool)
    for j in range(1, k // 2 + 1):
        for i in range(n):
            adj[i, (i + j) % n] = adj[(i + j) % n, i] = True
    for j in range(1, k // 2 + 1):
        for i in range(n):
            old = (i + j) % n
            if rng.random() < p and adj[i, old]:
                free = np.flatnonzero(~adj[i])
                free = free[free != i]
                new = rng.choice(free)
                adj[i, old] = adj[old, i] = False
                adj[i, new] = adj[new, i] = True
    return adj.astype(float)


def cunit(n, rng):
    v = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    return v / np.linalg.norm(v)


def motifs(d, n_f, m, rng):
    """m motifs en paires (A, A') identiques sur F, hors-F orthogonaux."""
    xi = np.zeros((d, m), dtype=complex)
    for p in range(m // 2):
        f = cunit(n_f, rng)
        g1, g2 = cunit(d - n_f, rng), cunit(d - n_f, rng)
        g2 -= np.vdot(g1, g2) * g1
        g2 /= np.linalg.norm(g2)
        for col, g in ((2 * p, g1), (2 * p + 1, g2)):
            xi[:n_f, col] = np.sqrt(BETA) * f
            xi[n_f:, col] = np.sqrt(1 - BETA) * g
    return xi


def f_probs(E, V, n_f, C, t, diffusive):
    """|psi_i(t)|^2 sur F, états normalisés sur les D dimensions. C : coefficients propres."""
    if diffusive:
        amp = np.exp(-(E - E[0]) * t)[:, None] * C
        amp /= np.linalg.norm(amp, axis=0)
    else:
        amp = np.exp(-1j * E * t)[:, None] * C
    return np.abs(V[:n_f] @ amp) ** 2


def gain(q_cue, q_ref, m):
    """G = P - 1/2 par motif (moyenne sur les indices), w_F, réussite résolue."""
    w_ref = q_ref.sum(0)
    cond = q_ref / np.where(w_ref > 0, w_ref, 1.0)
    G = np.zeros(m)
    W = np.zeros(m)
    for p in range(m):
        other = p ^ 1
        diff = cond[:, p] - cond[:, other]
        score = 0.5 * np.sign(diff) * (np.abs(diff) > TIE * (cond[:, p] + cond[:, other]))
        q = q_cue[:, p * N_CUES:(p + 1) * N_CUES]
        G[p] = (score @ q).mean()
        W[p] = q.sum(0).mean()
    return G.mean(), W.mean()


def run(d, seed, kappa):
    rng = np.random.default_rng([seed, d])
    n_f, m = d // 8, d // 32
    adj = watts_strogatz(d, 8, 0.1, rng)
    lap = np.diag(adj.sum(1)) - adj
    xi = motifs(d, n_f, m, rng)
    cues = np.zeros((d, m * N_CUES), dtype=complex)
    for p in range(m):
        for c in range(N_CUES):
            v = xi[:, p] + SIGMA * cunit(d, rng)
            cues[:, p * N_CUES + c] = v / np.linalg.norm(v)

    H = kappa * lap - xi @ xi.conj().T
    assert np.abs(H - H.conj().T).max() < 1e-12
    E, V = np.linalg.eigh(H)
    assert np.abs(V.conj().T @ V - np.eye(d)).max() < 1e-10
    tau = 2 * np.pi / (E[-1] - E[0])
    C_ref, C_cue = V.conj().T @ xi, V.conj().T @ cues

    # contrôle : sans aucun couplage F - extérieur
    H_cut = H.copy()
    H_cut[:n_f, n_f:] = 0
    H_cut[n_f:, :n_f] = 0
    Ec, Vc = np.linalg.eigh(H_cut)
    Cc_ref, Cc_cue = Vc.conj().T @ xi, Vc.conj().T @ cues

    res = {"tau": float(tau), "E0_gap": float(E[1] - E[0])}
    times = np.concatenate([[0.0], T_GRID, T_LONG])
    for name, diff in (("u", False), ("d", True)):
        G, W, Gcut = [], [], []
        for t in times * tau:
            g, w = gain(f_probs(E, V, n_f, C_cue, t, diff), f_probs(E, V, n_f, C_ref, t, diff), m)
            G.append(g)
            W.append(w)
            gc, _ = gain(f_probs(Ec, Vc, n_f, Cc_cue, t, diff),
                         f_probs(Ec, Vc, n_f, Cc_ref, t, diff), m)
            Gcut.append(gc)
        res["G_" + name], res["w_" + name], res["Gcut_" + name] = G, W, Gcut
    # petit temps, hors grille : contrôle G_u/G_d -> 1
    for name, diff in (("u", False), ("d", True)):
        res["G0_" + name] = [
            gain(f_probs(E, V, n_f, C_cue, t * tau, diff), f_probs(E, V, n_f, C_ref, t * tau, diff), m)[0]
            for t in (1e-4, 1e-3)]

    # brassage unitaire : moyenne sur temps infini (spectre non dégénéré)
    pop = np.abs(C_cue) ** 2
    node_F = (np.abs(V[:n_f]) ** 2).sum(0)
    res["wF_inf"] = float((node_F @ pop).mean())
    res["survie_inf"] = float((pop ** 2).sum(0).mean())        # retour sur l'indice
    res["dim_eff"] = float((1.0 / (pop ** 2).sum(0)).mean())   # états propres peuplés
    res["ipr_noeuds_D"] = float(d * (np.abs(V) ** 4).sum(0).mean())
    return res


def main():
    out, t0 = {}, time.time()
    total, done = len(DIMS) * len(KAPPAS) * len(SEEDS), 0
    for d in DIMS:
        for kappa in KAPPAS:
            runs = []
            for seed in SEEDS:
                runs.append(run(d, seed, kappa))
                done += 1
                print(f"[{done}/{total}] D={d} kappa={kappa} graine={seed} ({time.time() - t0:.0f}s)", flush=True)
            out[f"{d}|{kappa}"] = runs
            OUT.parent.mkdir(parents=True, exist_ok=True)
            OUT.write_text(json.dumps({"T_grid": T_GRID.tolist(), "T_long": T_LONG.tolist(), "runs": out}))



def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = json.loads(OUT.read_text())
    n = len(T_GRID)
    fig, axes = plt.subplots(len(DIMS), len(KAPPAS), figsize=(11, 8), sharex=True, sharey=True)
    for i, d in enumerate(DIMS):
        for j, kappa in enumerate(KAPPAS):
            ax = axes[i, j]
            for name, color, label in (("u", "#2a78d6", "unitaire"), ("d", "#eb6834", "diffusif")):
                G = np.array([r["G_" + name] for r in data["runs"][f"{d}|{kappa}"]])[:, 1:n + 1]
                m, se = G.mean(0), G.std(0, ddof=1) / np.sqrt(len(G))
                ax.fill_between(T_GRID, m - se, m + se, color=color, alpha=0.2, lw=0)
                ax.plot(T_GRID, m, color=color, lw=2, label=label)
                k = m.argmax()
                ax.plot(T_GRID[k], m[k], "o", color=color, ms=8, mec="white", mew=2)
            ax.set_xscale("log")
            ax.set_title(f"D = {d}, κ = {kappa}", fontsize=10)
            ax.grid(color="#e5e5e2", lw=0.6)
            ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("t / τ")
    for ax in axes[:, 0]:
        ax.set_ylabel("G = P − 1/2")
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Étape 0 (exploratoire, 5 graines, bande = erreur-type, point = maximum)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT.with_suffix(".png"), dpi=130)


if __name__ == "__main__":
    main()
    figure()
