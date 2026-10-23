"""Séquençage endogène complet -- W_hebb (R, ancrage symétrique) + μW_seq
(I, flux directionnel) + K_ana/Born (cliquet stochastique non linéaire),
2026-10-11, proposition de Gémini après le diagnostic du point fixe
linéaire (section précédente -- `dz/dt=(-I+μW_seq)z` converge
inévitablement vers le vecteur propre dominant, théorème spectral, pas
un bug).

Cadre M=R+iI (tel que proposé par Gémini, confirmé par Bertrand) :
  - R = W_hebb symétrique standard (`Σ_k ξ_k ξ_k†`, diagonale nulle) --
    ancre les 4 attracteurs A,B,C,D comme minima d'énergie classiques
    (déjà la construction validée partout ailleurs dans ce projet).
  - I = composante antisymétrique orientée W_seq (déjà construite,
    section précédente) -- force la poussée k->k+1.
  - K_ana = canal de décision Born, DÉJÀ validé ailleurs dans ce projet
    (`λ_saut(t)=K0·p_max(t)^γ`) -- agit comme cliquet stochastique non
    linéaire : dès qu'un noeud est atteint (seuil de certitude p_max),
    le saut de Born NETTOIE les composantes résiduelles (collapse sur
    le noeud gagnant, état pur) et réinjecte une onde pure qui repart
    sous l'effet de μW_seq -- rompt la linéarité qui condamnait le test
    précédent à un seul point fixe.

Question posée (Gémini) : ce verrouillage discret résout-il la
convergence vers le point fixe et produit-il une traversée séquentielle
propre A->B->C->D (plusieurs événements de collapse successifs, chacun
sur le noeud suivant, pas un seul collapse initial puis blocage) ?

PORTÉE : réutilise `build_w_seq` (section précédente, déjà construit),
  le mécanisme de saut de Born déjà validé (`run_dissipative_recall`,
  `experiment_hopfield_hermitian_capacity.py`) -- recombinaison de deux
  mécanismes déjà testés séparément, aucune nouvelle primitive physique.
"""
import math
import sys

import matplotlib.pyplot as plt
import torch

sys.path.insert(0, ".")
from scripts.experiment_measure_b_circle_square import (
    build_circle_outline_shape, build_square_outline_shape,
    build_diamond_outline_shape, build_triangle_outline_shape)
from scripts.experiment_measure_b_hebbian_sequence import build_w_seq, normalized_overlap

BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
PURPLE = "#8456b8"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
SURFACE = "#fcfcfb"

GRID_SIDE = 20


def build_w_hebb_sym(xis):
    """R = Sum_k xi_k xi_k† (diagonale nulle) -- ancrage symetrique
    standard, meme convention que `build_n_pattern_weights`
    (src/superposition/patterns.py, deja valide partout ailleurs) --
    pas de /N ici pour rester a la meme echelle que W_seq (construit
    sans /N egalement, section precedente)."""
    n = xis[0].shape[0]
    w = torch.zeros(n, n, dtype=torch.complex128)
    for xi in xis:
        w += torch.outer(xi, xi.conj())
    w = w - torch.diag(torch.diagonal(w))
    return w


def relax_with_kana(z0, w_hebb, w_seq, mu, k0, gamma, dt_small, n_steps, xis, seed,
                     refractory_steps=0):
    """dz/dt = -z + W_hebb*z + mu*W_seq*z (derive continue), avec saut de
    Born declenche par p_max(t) (meme mecanisme que K_ana ailleurs dans
    ce projet) -- collapse = etat REINITIALISE au motif pur gagnant
    (nettoie les composantes residuelles), puis la derive continue
    reprend depuis cette ancre.

    `refractory_steps` -- PERIODE REFRACTAIRE apres chaque collapse,
    AUCUN nouveau saut possible pendant cette fenetre (2026-10-11,
    correctif necessaire -- juste apres un collapse, p_max=1 EXACTEMENT
    contre le motif venant d'etre tire, donc le taux de saut est
    maximal, pas minimal : sans periode refractaire, le systeme
    re-declenche en cascade quasi a chaque pas, sequence chaotique
    observee avant correctif)."""
    gen = torch.Generator().manual_seed(seed)
    z = z0.clone()
    trace = [z.clone()]
    collapse_events = []
    steps_since_collapse = refractory_steps  # autorise un saut des le depart
    for step in range(n_steps):
        z = z + dt_small * (-z + (w_hebb @ z) + mu * (w_seq @ z))
        steps_since_collapse += 1

        overlaps_sq = torch.stack([
            (xi.conj() @ (z / z.norm())).abs() ** 2 for xi in xis])
        p_max = overlaps_sq.max().item()
        if steps_since_collapse > refractory_steps:
            rate = k0 * (p_max ** gamma)
            p_jump = 1.0 - math.exp(-rate * dt_small) if rate > 0 else 0.0
            if p_jump > 0 and torch.rand((), generator=gen).item() < p_jump:
                probs = overlaps_sq / overlaps_sq.sum().clamp(min=1e-12)
                drawn_idx = torch.multinomial(probs, 1, generator=gen).item()
                z = xis[drawn_idx].clone()
                collapse_events.append((step * dt_small, drawn_idx))
                steps_since_collapse = 0

        trace.append(z.clone())
    return trace, collapse_events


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
    print(f"Norme Frobenius : W_hebb={w_hebb.norm().item():.4f}  W_seq={w_seq.norm().item():.4f}")

    dt_small = 0.02
    n_steps = 3000
    mu = 2.0

    # calibration rapide de k0/gamma/periode refractaire (meme discipline
    # que partout ailleurs dans ce projet -- un seul changement a la fois)
    refractory_steps = 50  # 1.0 unite de temps (dt=0.02) -- laisse mu*W_seq agir
    print(f"\nCalibration k0/gamma (periode refractaire={refractory_steps} pas, "
          f"1 graine, nombre d'evenements de collapse) :")
    for k0_try, gamma_try in [(5, 4), (20, 4), (50, 4), (50, 8), (200, 8)]:
        _, events = relax_with_kana(shapes[0], w_hebb, w_seq, mu, k0_try, gamma_try,
                                     dt_small, n_steps, xis, seed=0,
                                     refractory_steps=refractory_steps)
        seq = [names[i][0] for t, i in events]
        print(f"  k0={k0_try}, gamma={gamma_try} : {len(events)} evenements -- sequence={''.join(seq)}")

    k0, gamma = 50, 8
    trace, events = relax_with_kana(shapes[0], w_hebb, w_seq, mu, k0, gamma,
                                     dt_small, n_steps, xis, seed=0,
                                     refractory_steps=refractory_steps)
    print(f"\nRetenu : k0={k0}, gamma={gamma}, mu={mu}, periode refractaire={refractory_steps} pas")
    print("Evenements de collapse (temps, noeud atteint) :")
    for t, idx in events:
        print(f"  t={t:.3f}  -> {names[idx]}")

    m_traces = {name: [] for name in names}
    for z_t in trace:
        for name, z_shape in zip(names, shapes):
            m_traces[name].append(normalized_overlap(z_shape, z_t))
    t_vals = [i * dt_small for i in range(len(trace))]

    fig, ax = plt.subplots(figsize=(10, 5.0), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=TEXT_SECONDARY)
    colors = [BLUE, ORANGE, AQUA, PURPLE]
    for name, color in zip(names, colors):
        ax.plot(t_vals, m_traces[name], color=color, linewidth=2, label=name)
    for t, idx in events:
        ax.axvline(t, color=TEXT_SECONDARY, linestyle="--", linewidth=0.8, alpha=0.6)
    ax.set_xlabel("t (pas de relaxation, dt=0.02)", color=TEXT_PRIMARY)
    ax.set_ylabel("recouvrement normalise m(t)", color=TEXT_PRIMARY)
    ax.set_ylim(-0.03, 1.05)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title(f"W_hebb + mu*W_seq + K_ana (k0={k0}, gamma={gamma}, mu={mu}) -- "
                 f"{len(events)} evenements de collapse (pointilles)",
                 fontsize=11, color=TEXT_PRIMARY)
    fig.tight_layout()
    out_profile = "docs/results/fig_measure_b_hebbien_kana_profils_2026-10-11.png"
    fig.savefig(out_profile, dpi=150, facecolor=SURFACE)
    print(f"\nSauvegarde : {out_profile}")

    # frise -- premiere traversee propre (A->B->C->D) : echantillonnage AUX
    # instants de collapse eux-memes (pics purs, tres etroits dans le
    # temps -- un echantillonnage regulier les manque presque totalement,
    # cf. premiere version de cette figure) + un point milieu entre
    # chaque paire de collapses consecutifs (phase de relaxation mixte,
    # pour montrer le contraste)
    # NB indexation : trace[0]=etat initial, trace[n] = etat APRES le
    # n-ieme pas de la boucle (step=n-1) -- un collapse enregistre a
    # "step" (t_evt=step*dt_small) est donc visible dans trace[step+1],
    # PAS trace[step] (qui est l'etat juste AVANT le collapse). Bug
    # d'indexation trouve et corrige ici (2026-10-11) -- la premiere
    # version de cette figure montrait l'etat juste avant chaque
    # collapse, jamais l'etat pur resultant.
    panels = [(trace[0], "t=0.00 (A, pur)")]
    for k in range(4):
        t_evt, idx_shape = events[k]
        idx_step = round(t_evt / dt_small) + 1
        if k > 0:
            t_prev = events[k - 1][0]
            idx_mid = round(((t_prev + t_evt) / 2) / dt_small)
            panels.append((trace[idx_mid], f"t={idx_mid*dt_small:.2f} (relaxation)"))
        panels.append((trace[idx_step], f"t={t_evt:.2f} ({names[idx_shape][0]}, pur)"))

    fig2, axes = plt.subplots(1, len(panels), figsize=(2.6 * len(panels), 3.0), facecolor=SURFACE)
    for ax2, (z_t, label) in zip(axes, panels):
        grid = z_t.abs().reshape(gs, gs).numpy()
        ax2.imshow(grid, cmap="Blues", vmin=0, vmax=max(z_t.abs().max().item(), 1e-6), origin="upper")
        ax2.set_xticks([])
        ax2.set_yticks([])
        ax2.set_title(label, fontsize=9, color=TEXT_PRIMARY)
        for spine in ax2.spines.values():
            spine.set_visible(False)
    fig2.suptitle("Premiere traversee propre A->B->C->D -- echantillonnage AUX instants "
                  "de collapse (etats purs) + relaxation intermediaire",
                  fontsize=12, color=TEXT_PRIMARY)
    fig2.tight_layout(rect=[0, 0, 1, 0.88])
    out_frames_early = "docs/results/fig_measure_b_hebbien_kana_frises_traversee_2026-10-11.png"
    fig2.savefig(out_frames_early, dpi=150, facecolor=SURFACE)
    print(f"Sauvegarde : {out_frames_early}")

    # frise -- vue complete sur toute la fenetre (illustre l'errance apres D)
    n_frames_full = 12
    idx_frames_full = [round(i * (len(trace) - 1) / (n_frames_full - 1)) for i in range(n_frames_full)]
    fig3, axes3 = plt.subplots(1, n_frames_full, figsize=(2.3 * n_frames_full, 2.8), facecolor=SURFACE)
    for ax3, idx in zip(axes3, idx_frames_full):
        z_t = trace[idx]
        grid = z_t.abs().reshape(gs, gs).numpy()
        ax3.imshow(grid, cmap="Blues", vmin=0, vmax=z_t.abs().max().item(), origin="upper")
        ax3.set_xticks([])
        ax3.set_yticks([])
        ax3.set_title(f"t={idx*dt_small:.1f}", fontsize=9, color=TEXT_PRIMARY)
        for spine in ax3.spines.values():
            spine.set_visible(False)
    fig3.suptitle("Vue complete sur toute la fenetre (t=0 a t=60) -- traversee initiale "
                  "puis errance B/C/D", fontsize=12, color=TEXT_PRIMARY)
    fig3.tight_layout(rect=[0, 0, 1, 0.86])
    out_frames_full = "docs/results/fig_measure_b_hebbien_kana_frises_complete_2026-10-11.png"
    fig3.savefig(out_frames_full, dpi=150, facecolor=SURFACE)
    print(f"Sauvegarde : {out_frames_full}")
