"""Raffinement de la résolution temporelle + comparaison signal
instantané vs moyenne glissante pour `a_rel(t)`, cf. docs/DevPlan.md.

Diagnostic précédent : `a_rel(t)` oscille à une fréquence proche de la
limite de résolution de la grille temporelle (`dt_small=0,1` de
l'exploration initiale, alors que la période de battement la plus
rapide du spectre de `W_total` est `~0,255`). Ici : `dt_small` raffiné
d'un facteur 10, et comparaison entre le signal instantané et sa
moyenne glissante causale (fenêtre couvrant plusieurs périodes de
battement) comme candidat de pilotage pour la loi de saut.

Exploration, pas confirmatoire.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import math

import torch

from src.hermitian.tied_ffn import TiedHermitianFFN

D_MODEL, D_FF, T_TOKENS = 16, 32, 5
EMBED_DIM = T_TOKENS * D_MODEL
LANDSCAPE_SEED = 14
DT_TOTAL = 60.0
N_SUBSTEPS_FINE = 6000  # dt_small = 0.01, x10 plus fin que l'exploration initiale
SMOOTH_WINDOW_TIME = 1.0  # ~4 périodes de battement les plus rapides (~0.255)
GAMMA_GRID = [1.0, 3.0, 6.0, 12.0]
K0 = 10.0
M_TRAJECTORIES = 15
SEED = 2222


def build_w_att(k_real, k_imag):
    k = torch.complex(k_real, k_imag)
    w = torch.zeros(EMBED_DIM, EMBED_DIM, dtype=torch.complex64)
    for t in range(T_TOKENS):
        kt = k[t]
        w[t * D_MODEL:(t + 1) * D_MODEL, t * D_MODEL:(t + 1) * D_MODEL] = torch.outer(kt, kt.conj())
    return w


def build_w_ffn(w1_real, w1_imag):
    w1 = torch.complex(w1_real, w1_imag)
    block = w1.conj().T @ w1
    w = torch.zeros(EMBED_DIM, EMBED_DIM, dtype=torch.complex64)
    for t in range(T_TOKENS):
        w[t * D_MODEL:(t + 1) * D_MODEL, t * D_MODEL:(t + 1) * D_MODEL] = block
    return w


def a_rel(psi, comm):
    return torch.vdot(psi, (1j * comm) @ psi).real.item()


def zero_crossings(trace: list[float]) -> int:
    signs = [1 if v >= 0 else -1 for v in trace]
    return sum(1 for i in range(1, len(signs)) if signs[i] != signs[i - 1])


def run_jump_test(u_small, z0, comm, eigvecs, dt_small, window_steps, gamma_grid, generator):
    """Teste la loi de saut sur (a) le signal instantané, (b) sa moyenne
    glissante causale — même paysage, même grille de gamma."""
    results = {"instant": {}, "smoothed": {}}
    for signal_kind in ("instant", "smoothed"):
        for gamma in gamma_grid:
            collapses, first_jump_steps, a_jumps = 0, [], []
            for _ in range(M_TRAJECTORIES):
                z = z0.clone()
                window = []
                # calibration a_min/a_max sur une trajectoire de référence (déterministe, avant le tirage)
                collapsed_at, a_at_jump = None, None
                with torch.no_grad():
                    for step in range(N_SUBSTEPS_FINE):
                        z = u_small @ z
                        raw = a_rel(z, comm)
                        window.append(raw)
                        if len(window) > window_steps:
                            window.pop(0)
                        value = raw if signal_kind == "instant" else sum(window) / len(window)
                        # normalisation grossière (repère fixe, cf. calibration ci-dessous)
                        rate = K0 * (min(1.0, abs(value) / A_SCALE[signal_kind]) ** gamma)
                        p_jump = 1.0 - math.exp(-rate * dt_small) if rate > 0 else 0.0
                        if p_jump > 0 and torch.rand((), generator=generator).item() < p_jump:
                            probs = (eigvecs.conj().T @ z).abs() ** 2
                            probs = probs / probs.sum()
                            outcome = torch.multinomial(probs, 1, generator=generator).item()
                            z = eigvecs[:, outcome].clone().to(torch.complex64)
                            collapsed_at, a_at_jump = step, value
                            break
                if collapsed_at is not None:
                    collapses += 1
                    first_jump_steps.append(collapsed_at)
                    a_jumps.append(abs(a_at_jump))
            pct = 100.0 * collapses / M_TRAJECTORIES
            mean_step = sum(first_jump_steps) / len(first_jump_steps) if first_jump_steps else float("nan")
            mean_a = sum(a_jumps) / len(a_jumps) if a_jumps else float("nan")
            results[signal_kind][gamma] = (pct, mean_step, mean_a)
    return results


def main() -> None:
    global A_SCALE
    torch.manual_seed(LANDSCAPE_SEED)
    k_real = torch.randn(T_TOKENS, D_MODEL)
    k_imag = torch.randn(T_TOKENS, D_MODEL)
    ffn = TiedHermitianFFN(D_MODEL, D_FF)
    ffn.eval()
    w1_real = ffn.fc1.fc_real.weight.detach()
    w1_imag = ffn.fc1.fc_imag.weight.detach()

    w_att = build_w_att(k_real, k_imag)
    w_ffn = build_w_ffn(w1_real, w1_imag)
    w_total = w_att + w_ffn
    comm = w_ffn @ w_att - w_att @ w_ffn
    eigvals, eigvecs = torch.linalg.eigh(w_total)
    eigvals_att, eigvecs_att = torch.linalg.eigh(w_att)
    z0 = eigvecs_att[:, -1].clone().to(torch.complex64)

    dt_small = DT_TOTAL / N_SUBSTEPS_FINE
    window_steps = max(1, round(SMOOTH_WINDOW_TIME / dt_small))
    u_small = torch.linalg.matrix_exp(-1j * w_total * dt_small)

    print(f"dt_small raffiné = {dt_small} (x10 plus fin), fenêtre de lissage = "
          f"{SMOOTH_WINDOW_TIME} unités de temps ({window_steps} sous-pas)\n")

    # Référence : trace complète (déterministe) pour caractériser les deux signaux
    z = z0.clone()
    raw_trace, smooth_trace = [], []
    window = []
    with torch.no_grad():
        for _ in range(N_SUBSTEPS_FINE):
            z = u_small @ z
            raw = a_rel(z, comm)
            raw_trace.append(raw)
            window.append(raw)
            if len(window) > window_steps:
                window.pop(0)
            smooth_trace.append(sum(window) / len(window))

    raw_t, smooth_t = torch.tensor(raw_trace), torch.tensor(smooth_trace)
    print(f"Signal instantané : min={raw_t.min():.4f} max={raw_t.max():.4f} "
          f"changements de signe (100 premiers sous-pas)={zero_crossings(raw_trace[:100])}")
    print(f"Signal lissé      : min={smooth_t.min():.4f} max={smooth_t.max():.4f} "
          f"changements de signe (100 premiers sous-pas)={zero_crossings(smooth_trace[:100])}\n")

    A_SCALE = {"instant": raw_t.abs().max().item(), "smoothed": smooth_t.abs().max().item()}

    generator = torch.Generator().manual_seed(SEED)
    results = run_jump_test(u_small, z0, comm, eigvecs, dt_small, window_steps, GAMMA_GRID, generator)

    for kind in ("instant", "smoothed"):
        print(f"--- Signal {kind} ---")
        print(f"{'gamma':>6}  {'% effondrées':>13}  {'<pas du 1er saut>':>18}  {'<|a| au saut>':>14}")
        for gamma in GAMMA_GRID:
            pct, mean_step, mean_a = results[kind][gamma]
            print(f"{gamma:>6.1f}  {pct:>12.1f}%  {mean_step:>18.1f}  {mean_a:>14.4f}")
        print()


if __name__ == "__main__":
    main()
