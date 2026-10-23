"""Mesure B -- transport séquentiel A->B->C->D sous un générateur de
CHAÎNE OUVERTE unique (2026-10-10, protocole exact proposé par Gémini,
distinct du relais de générateurs à 2 niveaux commutés testé juste
avant -- cf. échange avec Bertrand sur la non-correspondance).

Construction (telle que spécifiée par Gémini) :
  1. Base orthonormée de Gram-Schmidt {e1,e2,e3,e4} sur LES 4 FORMES À
     LA FOIS (pas segment par segment) -- orthogonalise séquentiellement
     z_B contre e1, z_C contre {e1,e2}, z_D contre {e1,e2,e3}.
  2. H_seq = i * sum_{k=1}^{3} (|e_{k+1}><e_k| - |e_k><e_{k+1}|) --
     opérateur de chaîne ouverte (tridiagonal dans la base {e1..e4}, nul
     hors de ce sous-espace par construction, même principe de
     confinement exact que `build_confined_generator`).
  3. UNE SEULE évolution continue z(t)=e^{-iH_seq t}z_A, pas de
     commutation de générateur -- teste si l'onde transite proprement
     de noeud en noeud ou fuit prématurément vers C/D.

PORTÉE : réutilise les formes creuses déjà validées
  (`build_circle_outline_shape`/`build_square_outline_shape`,
  `experiment_measure_b_circle_square.py`) + deux nouvelles formes
  creuses (losange, triangle) ajoutées pour ce test précis -- aucune
  nouvelle primitive physique, le générateur de chaîne généralise
  directement `build_confined_generator` (2 noeuds -> N noeuds).
"""
import math
import sys

import matplotlib.pyplot as plt
import torch

sys.path.insert(0, ".")
from scripts.experiment_measure_b_circle_square import (
    build_circle_outline_shape, build_square_outline_shape,
    build_diamond_outline_shape, build_triangle_outline_shape)

BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
PURPLE = "#8456b8"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
SURFACE = "#fcfcfb"

GRID_SIDE = 20


def gram_schmidt_basis(shapes):
    """Orthonormalise shapes[0..k] SEQUENTIELLEMENT (chacune orthogonalisee
    contre TOUTES les precedentes deja construites) -- generalisation
    directe du couple {e1,e2} de `build_confined_generator` a N formes."""
    basis = []
    for z in shapes:
        v = z.clone()
        for e in basis:
            v = v - (e.conj() @ v) * e
        norm = v.norm()
        basis.append(v / norm)
    return basis


def build_sequential_chain_generator(basis):
    """H_seq = i * sum_k (|e_{k+1}><e_k| - |e_k><e_{k+1}|) -- chaine
    ouverte sur la base orthonormee `basis` (longueur n_nodes), confinee
    exactement a span(basis) (hermitien par construction, meme principe
    que `build_confined_generator`)."""
    n = basis[0].shape[0]
    h = torch.zeros(n, n, dtype=torch.complex128)
    for k in range(len(basis) - 1):
        ek, ek1 = basis[k], basis[k + 1]
        h += 1j * (torch.outer(ek1, ek.conj()) - torch.outer(ek, ek1.conj()))
    herm_err = (h - h.conj().T).abs().max().item()
    return h, herm_err


def normalized_overlap(z_shape, z_t):
    """|<z_shape|z_t>|^2 / (||z_shape||^2 ||z_t||^2) -- cosinus au carre,
    independant de la densite de pixels, meme convention que le reste
    de la serie Mesure B."""
    num = (z_shape.conj() @ z_t).abs().item() ** 2
    den = (z_shape.norm().item() ** 2) * (z_t.norm().item() ** 2)
    return num / den


if __name__ == "__main__":
    gs = GRID_SIDE
    names = ["A (anneau)", "B (cadre)", "C (losange)", "D (triangle)"]
    shapes = [
        build_circle_outline_shape(radius=5.0, thickness=2.0, grid_side=gs),
        build_square_outline_shape(half_side=7.0, thickness=2.0, grid_side=gs),
        build_diamond_outline_shape(half_diag=8.0, thickness=2.0, grid_side=gs),
        build_triangle_outline_shape(size=8.0, thickness=2.0, grid_side=gs),
    ]
    for name, z in zip(names, shapes):
        print(f"{name} : norme^2={z.norm().item()**2:.0f}")

    basis = gram_schmidt_basis(shapes)
    # verification orthonormalite
    gram = torch.zeros(4, 4, dtype=torch.complex128)
    for i in range(4):
        for j in range(4):
            gram[i, j] = basis[i].conj() @ basis[j]
    ortho_err = (gram - torch.eye(4, dtype=torch.complex128)).abs().max().item()
    print(f"\nErreur d'orthonormalite de la base {{e1..e4}} : {ortho_err:.2e}")

    h_seq, herm_err = build_sequential_chain_generator(basis)
    print(f"Hermiticite H_seq : {herm_err:.2e}")

    eigvals, eigvecs = torch.linalg.eigh(h_seq)
    nonzero_eigvals = sorted([e.item() for e in eigvals if abs(e.item()) > 1e-9])
    print(f"Valeurs propres non nulles de H_seq : {[f'{e:.4f}' for e in nonzero_eigvals]}")
    print("(reference theorique chaine ouverte a 4 sites, couplage unite : "
          "+-2cos(pi/5)=+-1.618, +-2cos(2pi/5)=+-0.618)")

    # fenetre de temps : scan exploratoire pour reperer le premier pic de m_D(t)
    z0 = shapes[0]
    c0 = eigvecs.conj().T @ z0
    t_scan = [i * 0.01 for i in range(1500)]
    m_traces = {name: [] for name in names}
    for t in t_scan:
        c_t = c0 * torch.exp(-1j * eigvals * t)
        z_t = eigvecs @ c_t
        for name, z_shape in zip(names, shapes):
            m_traces[name].append(normalized_overlap(z_shape, z_t))

    t_peak_d = t_scan[max(range(len(t_scan)), key=lambda i: m_traces[names[3]][i])]
    t_fin = min(t_peak_d * 1.3, t_scan[-1])
    print(f"\nPremier pic de m_D(t) repere a t={t_peak_d:.3f} -- fenetre retenue : "
          f"t in [0, {t_fin:.3f}]")

    n_frames = 9
    fig, axes = plt.subplots(1, n_frames, figsize=(2.6 * n_frames, 3.0), facecolor=SURFACE)
    for i, ax in enumerate(axes):
        t = t_fin * i / (n_frames - 1)
        c_t = c0 * torch.exp(-1j * eigvals * t)
        z_t = eigvecs @ c_t
        grid = z_t.abs().reshape(gs, gs).numpy()
        ax.imshow(grid, cmap="Blues", vmin=0, vmax=z_t.abs().max().item(), origin="upper")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"t={t:.2f}", fontsize=9, color=TEXT_PRIMARY)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.suptitle("Transport sequentiel A(anneau)->B(cadre)->C(losange)->D(triangle) "
                  "sous H_seq (chaine ouverte unique)", fontsize=12, color=TEXT_PRIMARY)
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    out_frames = "docs/results/fig_measure_b_chaine_sequentielle_frises_2026-10-10.png"
    fig.savefig(out_frames, dpi=150, facecolor=SURFACE)
    print(f"Sauvegarde : {out_frames}")

    fig2, ax = plt.subplots(figsize=(8.5, 5.0), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=TEXT_SECONDARY)
    colors = [BLUE, ORANGE, AQUA, PURPLE]
    t_vals_plot = [t for t in t_scan if t <= t_fin]
    for name, color in zip(names, colors):
        vals = m_traces[name][:len(t_vals_plot)]
        ax.plot(t_vals_plot, vals, color=color, linewidth=2, label=name)
    ax.set_xlabel("t (rad)", color=TEXT_PRIMARY)
    ax.set_ylabel("recouvrement normalise m(t)", color=TEXT_PRIMARY)
    ax.set_ylim(-0.03, 1.05)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("Transport sequentiel -- profils de recouvrement m_A/m_B/m_C/m_D(t)",
                 fontsize=11, color=TEXT_PRIMARY)
    fig2.tight_layout()
    out_profile = "docs/results/fig_measure_b_chaine_sequentielle_profils_2026-10-10.png"
    fig2.savefig(out_profile, dpi=150, facecolor=SURFACE)
    print(f"Sauvegarde : {out_profile}")

    # diagnostic de fuite prematuree : t ou chaque m_X(t) atteint son maximum
    print("\nDiagnostic -- instant du maximum de chaque m_X(t) sur la fenetre :")
    for name in names:
        idx_max = max(range(len(t_vals_plot)), key=lambda i: m_traces[name][i])
        print(f"  {name} : pic a t={t_vals_plot[idx_max]:.3f}  "
              f"(valeur={m_traces[name][idx_max]:.4f})")

    # fuite premature : m_C ou m_D deja substantiels avant le pic de m_B ?
    idx_peak_b = max(range(len(t_vals_plot)), key=lambda i: m_traces[names[1]][i])
    m_c_at_b_peak = m_traces[names[2]][idx_peak_b]
    m_d_at_b_peak = m_traces[names[3]][idx_peak_b]
    print(f"\nAu pic de m_B (t={t_vals_plot[idx_peak_b]:.3f}) : "
          f"m_C={m_c_at_b_peak:.4f}  m_D={m_d_at_b_peak:.4f}")
    print("(fuite premature si ces valeurs sont deja comparables a m_B lui-meme, "
          "plutot que proches de 0)")
