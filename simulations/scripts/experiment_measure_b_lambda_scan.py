"""Balayage M(λ)=W_hebb+λ·W_seq sur le plan complexe de λ (2026-10-11,
demande de Bertrand -- généralisation de `M=R+iI` à un coefficient λ
libre sur le canal `I` (ici `W_seq`, le flux directionnel), plutôt que
`λ=i` fixe).

Dérivation préalable (à vérifier empiriquement, pas seulement supposer) :
`M(λ)` est hermitien ssi `(λI)†=λI`. Si `I` était réelle ANTISYMÉTRIQUE
stricte, ça imposerait `λ` purement imaginaire. Mais `W_seq` tel que
construit ici (`Σ_k ξ_{k+1}ξ_k†`, chaîne à sens unique) n'est PAS
antisymétrique au sens strict (seulement non-hermitien générique) --
donc la dérivation propre ne s'applique pas telle quelle. Ce script
MESURE directement l'erreur d'hermiticité et le comportement de la
dynamique sur un balayage de λ, plutôt que de supposer la conclusion.

PORTÉE : réutilise `build_w_hebb_sym`/`build_w_seq`
  (`experiment_measure_b_hebbian_sequence_kana.py`/
  `experiment_measure_b_hebbian_sequence.py`, déjà construits) -- pas de
  nouvelle primitive physique, un balayage de paramètre sur une
  construction déjà validée.
"""
import cmath
import math
import sys

import matplotlib.pyplot as plt
import torch

sys.path.insert(0, ".")
from scripts.experiment_measure_b_circle_square import (
    build_circle_outline_shape, build_square_outline_shape,
    build_diamond_outline_shape, build_triangle_outline_shape)
from scripts.experiment_measure_b_hebbian_sequence import build_w_seq, normalized_overlap
from scripts.experiment_measure_b_hebbian_sequence_kana import build_w_hebb_sym

BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
PURPLE = "#8456b8"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
SURFACE = "#fcfcfb"

GRID_SIDE = 20


def schrodinger_trace(z0, m, t_max, n_points):
    """z(t)=e^{-iMt}z0 -- evolution de Schrodinger (M non necessairement
    hermitien -- diagonalisation generale, pas eigh)."""
    eigvals, eigvecs = torch.linalg.eig(m.to(torch.complex128))
    eigvecs_inv = torch.linalg.inv(eigvecs)
    c0 = eigvecs_inv @ z0.to(torch.complex128)
    trace = []
    for i in range(n_points):
        t = t_max * i / (n_points - 1)
        c_t = c0 * torch.exp(-1j * eigvals * t)
        z_t = eigvecs @ c_t
        trace.append(z_t)
    return trace


if __name__ == "__main__":
    gs = GRID_SIDE
    names = ["A (anneau)", "B (cadre)", "C (losange)", "D (triangle)"]
    shapes = [
        build_circle_outline_shape(radius=5.0, thickness=2.0, grid_side=gs),
        build_square_outline_shape(half_side=7.0, thickness=2.0, grid_side=gs),
        build_diamond_outline_shape(half_diag=8.0, thickness=2.0, grid_side=gs),
        build_triangle_outline_shape(size=8.0, thickness=2.0, grid_side=gs),
    ]
    xis = [z / z.norm() for z in shapes]
    w_hebb = build_w_hebb_sym(xis)
    w_seq = build_w_seq(xis)

    w_seq_antisym_err = (w_seq + w_seq.T).abs().max().item()
    print(f"Erreur a l'antisymetrie stricte de W_seq (||W_seq+W_seq^T||_inf) : "
          f"{w_seq_antisym_err:.4f} -- NON NUL : W_seq n'est pas antisymetrique "
          f"au sens strict, la derivation 'lambda purement imaginaire' ne "
          f"s'applique pas telle quelle a cet objet precis.\n")

    # balayage : |lambda|=1 fixe, theta de 0 a 360 par pas de 30 deg
    t_max, n_points = 6.0, 300
    print(f"{'theta':>6} {'lambda':>18} {'herm_err M':>12} {'||z(t_max)||':>14} "
          f"{'ordre pics (A<B<C<D ?)':>25}")
    results = []
    for theta_deg in range(0, 360, 30):
        theta = math.radians(theta_deg)
        lam = cmath.exp(1j * theta)
        m = w_hebb + lam * w_seq
        herm_err = (m - m.conj().T).abs().max().item()

        trace = schrodinger_trace(shapes[0], m, t_max, n_points)
        norm_final = trace[-1].norm().item()

        # instant du pic de chaque forme (sur recouvrement NON normalise par
        # la norme de z(t), qui varie si M non hermitien -- on veut voir la
        # croissance/decroissance brute en plus de l'ordre)
        m_traces = {name: [] for name in names}
        for z_t in trace:
            for name, z_shape in zip(names, shapes):
                num = (z_shape.conj() @ z_t).abs().item() ** 2
                den = z_shape.norm().item() ** 2
                m_traces[name].append(num / den)  # pas normalise par ||z_t|| -- amplitude brute
        peak_times = {name: max(range(n_points), key=lambda i: m_traces[name][i]) for name in names}
        order_ok = (peak_times["A (anneau)"] <= peak_times["B (cadre)"]
                    <= peak_times["C (losange)"] <= peak_times["D (triangle)"])

        print(f"{theta_deg:>5}° {str(lam.real)[:5]+('+' if lam.imag>=0 else '')+str(lam.imag)[:5]+'j':>18} "
              f"{herm_err:>12.4f} {norm_final:>14.4f} {str(order_ok):>25}")
        results.append({"theta_deg": theta_deg, "lam": lam, "herm_err": herm_err,
                         "norm_final": norm_final, "order_ok": order_ok,
                         "m_traces": m_traces})

    # figure -- herm_err et norme finale en fonction de theta
    thetas = [r["theta_deg"] for r in results]
    herm_errs = [r["herm_err"] for r in results]
    norms = [r["norm_final"] for r in results]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), facecolor=SURFACE)
    ax = axes[0]
    ax.set_facecolor(SURFACE)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=TEXT_SECONDARY)
    ax.plot(thetas, herm_errs, color=BLUE, marker="o", linewidth=2)
    ax.axvline(90, color=TEXT_SECONDARY, linestyle="--", linewidth=1, label="λ=i (90°)")
    ax.axvline(270, color=TEXT_SECONDARY, linestyle="--", linewidth=1, label="λ=-i (270°)")
    ax.set_xlabel("arg(λ) (deg)", color=TEXT_PRIMARY)
    ax.set_ylabel("erreur d'hermiticité de M(λ)", color=TEXT_PRIMARY)
    ax.set_title("Hermiticité de M(λ)=W_hebb+λW_seq vs phase de λ", fontsize=10, color=TEXT_PRIMARY)
    ax.legend(frameon=False, fontsize=8)

    ax2 = axes[1]
    ax2.set_facecolor(SURFACE)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.tick_params(colors=TEXT_SECONDARY)
    ax2.plot(thetas, norms, color=ORANGE, marker="o", linewidth=2)
    ax2.axhline(1.0, color=TEXT_SECONDARY, linestyle=":", linewidth=1, label="norme conservée (unitaire)")
    ax2.axvline(90, color=TEXT_SECONDARY, linestyle="--", linewidth=1)
    ax2.axvline(270, color=TEXT_SECONDARY, linestyle="--", linewidth=1)
    ax2.set_xlabel("arg(λ) (deg)", color=TEXT_PRIMARY)
    ax2.set_ylabel(f"||z(t={t_max})|| (z0 norme 1)", color=TEXT_PRIMARY)
    ax2.set_yscale("log")
    ax2.set_title("Croissance/décroissance de norme vs phase de λ", fontsize=10, color=TEXT_PRIMARY)
    ax2.legend(frameon=False, fontsize=8)

    fig.suptitle("Balayage λ∈ℂ (|λ|=1) -- M(λ)=W_hebb+λ·W_seq", fontsize=12, color=TEXT_PRIMARY)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out = "docs/results/fig_measure_b_lambda_scan_2026-10-11.png"
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print(f"\nSauvegarde : {out}")
