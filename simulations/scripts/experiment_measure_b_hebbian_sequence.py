"""Séquençage endogène par mémoire hebbienne ASYMÉTRIQUE (2026-10-11,
alignement Bertrand/Gémini/Claude après l'échec de la chaîne unitaire
`H_seq` -- dispersion balistique confirmée le 2026-10-10).

Hypothèse testée (Gémini, confirmée par Bertrand) : dès qu'on passe en
régime DISSIPATIF non linéaire via la matrice classique de Hopfield
asymétrique `W_seq=Σ_k ξ_{k+1}ξ_k†` (mémoire hétéro-associative
séquentielle, théorie classique des réseaux de Hopfield -- PAS la
construction hermitienne/unitaire du spike chiral raté ni de `H_seq`),
l'horloge devient intrinsèque : la composante anti-hermitienne de
`M=R+iI` brise la réversibilité temporelle et oriente le flux ; la
dissipation (rétraction périodique, cliquet) empêche la fuite
prématurée déjà observée en régime unitaire pur.

Construction : même principe que le couplage `λ` imaginaire pur déjà
validé (`H_total=H_trans+iμW_hebb`, 2026-10-10, Mesure B) -- le canal
anti-hermitien `iμW` donne dz/dt=-iH_total z = ... + μWz, un terme RÉEL
qui entraîne un flux non unitaire. Ici, pas de `H_trans` (pas de
transport confiné par paire) : seule la dérive hebbienne séquentielle
`μW_seq` pilote la dynamique, avec rétraction sur la sphère à chaque
petit pas (dissipation/cliquet, même principe que `HermitianRMSNorm`
déjà utilisé ailleurs dans ce projet -- projette la dynamique sur une
variété bornée plutôt que de laisser l'amplitude diverger).

PORTÉE : réutilise les formes creuses déjà construites
  (`build_circle_outline_shape`/`build_square_outline_shape`/
  `build_diamond_outline_shape`/`build_triangle_outline_shape`,
  `experiment_measure_b_circle_square.py`) -- seule nouveauté : la
  construction `W_seq` et la dynamique dissipative associée (pas de
  nouvelle primitive de transport, recombinaison de mécanismes déjà
  validés : couplage hebbien asymétrique + rétraction).
"""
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


def build_w_seq(xis):
    """W_seq = Sum_k xi_{k+1} xi_k† -- memoire heteroassociative
    sequentielle classique (Hopfield asymetrique), xis deja normalises
    a norme unite. NON hermitien par construction (contrairement a
    W_hebb symetrique deja utilise partout ailleurs dans ce projet)."""
    n = xis[0].shape[0]
    w = torch.zeros(n, n, dtype=torch.complex128)
    for k in range(len(xis) - 1):
        w += torch.outer(xis[k + 1], xis[k].conj())
    return w


def normalized_overlap(z_shape, z_t):
    num = (z_shape.conj() @ z_t).abs().item() ** 2
    den = (z_shape.norm().item() ** 2) * (z_t.norm().item() ** 2)
    return num / den


def relax(z0, w_seq, mu, dt_small, n_steps, renorm_every=None):
    """Dynamique dissipative -- intégrateur a fuite standard (Hopfield
    continu) : dz/dt = -z + mu*W_seq*z, Euler explicite. PAS de
    renormalisation a chaque pas (contrairement a un premier essai,
    2026-10-11 -- renormaliser systematiquement a chaque petit pas est
    une dissipation trop forte, de type Zenon : tue la dynamique en un
    seul pas effectif au lieu de la laisser se deployer -- observe
    empiriquement, convergence instantanee vers un point fixe statique,
    aucune sequence temporelle). Renormalisation PERIODIQUE optionnelle
    (`renorm_every`, toutes les N pas) uniquement pour eviter le
    debordement numerique sur une fenetre longue -- preserve la
    dynamique relative entre deux renormalisations."""
    z = z0.clone()
    trace = [z.clone()]
    for step in range(n_steps):
        z = z + dt_small * (-z + mu * (w_seq @ z))
        if renorm_every and (step + 1) % renorm_every == 0:
            z = z / z.norm()
        trace.append(z.clone())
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
    w_seq = build_w_seq(xis)
    print(f"Norme de Frobenius W_seq : {w_seq.norm().item():.4f}")
    print(f"W_seq hermitien ? erreur={(w_seq - w_seq.conj().T).abs().max().item():.4f} "
          f"(doit etre non nul -- construction volontairement asymetrique)")

    # calibration rapide de mu (meme discipline que les balayages K_ana
    # deja faits dans ce projet -- un seul changement a la fois).
    # Correctif du 2026-10-11 : intégrateur a fuite (dz/dt=-z+mu*W_seq*z),
    # PAS de renormalisation a chaque pas -- un premier essai avec
    # retraction systematique (code precedent) convergeait en un seul pas
    # effectif vers un point fixe statique (sur-amortissement Zenon),
    # aucune sequence temporelle observable, quel que soit mu.
    dt_small = 0.02
    n_steps = 2000
    renorm_every = 25
    for mu_try in [1.0, 2.0, 5.0, 10.0]:
        trace_try = relax(shapes[0], w_seq, mu_try, dt_small, n_steps, renorm_every)
        m_d_peak = max(normalized_overlap(shapes[3], z) for z in trace_try)
        print(f"  mu={mu_try:.1f} : pic m_D sur la fenetre = {m_d_peak:.4f}")

    mu = 2.0  # retenu d'apres le balayage ci-dessus
    trace = relax(shapes[0], w_seq, mu, dt_small, n_steps, renorm_every)

    m_traces = {name: [] for name in names}
    for z_t in trace:
        for name, z_shape in zip(names, shapes):
            m_traces[name].append(normalized_overlap(z_shape, z_t))

    t_vals = [i * dt_small for i in range(len(trace))]

    print("\nInstant du maximum de chaque m_X(t) :")
    for name in names:
        idx_max = max(range(len(t_vals)), key=lambda i: m_traces[name][i])
        print(f"  {name} : pic a t={t_vals[idx_max]:.3f}  (valeur={m_traces[name][idx_max]:.4f})")

    idx_peak_b = max(range(len(t_vals)), key=lambda i: m_traces[names[1]][i])
    print(f"\nAu pic de m_B (t={t_vals[idx_peak_b]:.3f}, valeur={m_traces[names[1]][idx_peak_b]:.4f}) : "
          f"m_C={m_traces[names[2]][idx_peak_b]:.4f}  m_D={m_traces[names[3]][idx_peak_b]:.4f}")
    print("(comparer au resultat H_seq unitaire du 2026-10-10 : au pic de m_B=0.519, "
          "m_C=0.578 (deja superieur !) et m_D=0.295 -- fuite franche)")

    # figure -- profils de recouvrement
    fig, ax = plt.subplots(figsize=(8.5, 5.0), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=TEXT_SECONDARY)
    colors = [BLUE, ORANGE, AQUA, PURPLE]
    for name, color in zip(names, colors):
        ax.plot(t_vals, m_traces[name], color=color, linewidth=2, label=name)
    ax.set_xlabel("t (pas de relaxation, dt=0.02)", color=TEXT_PRIMARY)
    ax.set_ylabel("recouvrement normalise m(t)", color=TEXT_PRIMARY)
    ax.set_ylim(-0.03, 1.05)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title(f"Sequencage hebbien dissipatif (W_seq asymetrique, mu={mu}) -- "
                 f"profils m_A/m_B/m_C/m_D(t)", fontsize=11, color=TEXT_PRIMARY)
    fig.tight_layout()
    out_profile = "docs/results/fig_measure_b_hebbien_sequentiel_profils_2026-10-11.png"
    fig.savefig(out_profile, dpi=150, facecolor=SURFACE)
    print(f"\nSauvegarde : {out_profile}")

    # figure -- frise
    n_frames = 9
    idx_frames = [round(i * (len(trace) - 1) / (n_frames - 1)) for i in range(n_frames)]
    fig2, axes = plt.subplots(1, n_frames, figsize=(2.6 * n_frames, 3.0), facecolor=SURFACE)
    for ax2, idx in zip(axes, idx_frames):
        z_t = trace[idx]
        grid = z_t.abs().reshape(gs, gs).numpy()
        ax2.imshow(grid, cmap="Blues", vmin=0, vmax=z_t.abs().max().item(), origin="upper")
        ax2.set_xticks([])
        ax2.set_yticks([])
        ax2.set_title(f"t={t_vals[idx]:.2f}", fontsize=9, color=TEXT_PRIMARY)
        for spine in ax2.spines.values():
            spine.set_visible(False)
    fig2.suptitle(f"Sequencage hebbien dissipatif A(anneau)->B(cadre)->C(losange)->D(triangle), "
                  f"mu={mu}", fontsize=12, color=TEXT_PRIMARY)
    fig2.tight_layout(rect=[0, 0, 1, 0.88])
    out_frames = "docs/results/fig_measure_b_hebbien_sequentiel_frises_2026-10-11.png"
    fig2.savefig(out_frames, dpi=150, facecolor=SURFACE)
    print(f"Sauvegarde : {out_frames}")
