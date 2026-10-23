"""Hypothèse de stabilisation par persistance -- chaîne doublée
A->A->B->B->C->C->D->D (2026-10-11, proposition de Gémini en réponse au
taux de traversée propre mesuré à seulement 20% sur 10 graines, section
précédente).

Question posée : forcer un palier de confirmation sur chaque noeud
(deux décisions de Born consécutives sur le même motif avant de passer
au suivant) élève-t-il le taux de réussite au-delà des 20% mesurés sur
la chaîne simple, ou la multiplication des décisions de Born (8
événements au lieu de 4) dégrade-t-elle la chaîne (plus d'occasions de
dévier) ?

Construction : W_seq_double = Sum_k xi_seq[k+1] xi_seq[k]† sur la
séquence de VECTEURS (pas de motifs uniques) [A,A,B,B,C,C,D,D] --
inclut donc des transitions "sur soi-même" (A->A, B->B, ...) en plus
des transitions normales. La periode refractaire deja validee
(section precedente) est ce qui empeche qu'une transition vers soi-meme
devienne une cascade instantanee (meme garde-fou que celui qui avait
corrige le bug de cascade initial, 2026-10-11).

PORTÉE : réutilise `build_w_hebb_sym`/`relax_with_kana_complex`
  (sections précédentes, déjà validées) -- seule nouveauté : la
  construction de `W_seq` sur une séquence de cibles dupliquée, pas une
  nouvelle primitive physique.
"""
import math
import sys

import matplotlib.pyplot as plt
import torch

sys.path.insert(0, ".")
from scripts.experiment_measure_b_circle_square import (
    build_circle_outline_shape, build_square_outline_shape,
    build_diamond_outline_shape, build_triangle_outline_shape)
from scripts.experiment_measure_b_hebbian_sequence_kana import build_w_hebb_sym
from scripts.experiment_measure_b_lambda_kana_scan import relax_with_kana_complex

BLUE = "#2a78d6"
ORANGE = "#eb6834"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
SURFACE = "#fcfcfb"

GRID_SIDE = 20


def build_w_seq_from_index_sequence(xis, idx_seq):
    """Generalisation de `build_w_seq` a une sequence de VECTEURS
    (indices pouvant se repeter -- chaine doublee), pas seulement les
    motifs uniques."""
    n = xis[0].shape[0]
    w = torch.zeros(n, n, dtype=torch.complex128)
    for k in range(len(idx_seq) - 1):
        xi_k = xis[idx_seq[k]]
        xi_k1 = xis[idx_seq[k + 1]]
        w += torch.outer(xi_k1, xi_k.conj())
    return w


if __name__ == "__main__":
    gs = GRID_SIDE
    names = ["A", "B", "C", "D"]
    shapes = [
        build_circle_outline_shape(radius=5.0, thickness=2.0, grid_side=gs),
        build_square_outline_shape(half_side=7.0, thickness=2.0, grid_side=gs),
        build_diamond_outline_shape(half_diag=8.0, thickness=2.0, grid_side=gs),
        build_triangle_outline_shape(size=8.0, thickness=2.0, grid_side=gs),
    ]
    xis = [z / z.norm() for z in shapes]
    w_hebb = build_w_hebb_sym(xis)

    idx_seq_simple = [0, 1, 2, 3]
    idx_seq_double = [0, 0, 1, 1, 2, 2, 3, 3]
    w_seq_simple = build_w_seq_from_index_sequence(xis, idx_seq_simple)
    w_seq_double = build_w_seq_from_index_sequence(xis, idx_seq_double)

    lam = 2.0 + 0.0j  # theta=0 deg, regime dissipatif, meilleur taux mesure (20%)
    k0, gamma, refractory_steps = 50, 8, 50
    dt_small, n_steps = 0.02, 3000
    seeds = list(range(10))

    target_labels_simple = "ABCD"
    target_labels_double = "AABBCCDD"

    def run_scan(w_seq, target_labels, n_target_events):
        order_oks, p_max_means, n_events_list = [], [], []
        for seed in seeds:
            events = relax_with_kana_complex(shapes[0], w_hebb, w_seq, lam, k0, gamma,
                                              dt_small, n_steps, xis, seed=seed,
                                              refractory_steps=refractory_steps)
            seq = "".join(names[i] for _, i, _ in events[:n_target_events])
            order_oks.append(1.0 if seq == target_labels else 0.0)
            p_max_means.append((sum(p for _, _, p in events) / len(events))
                                if events else float("nan"))
            n_events_list.append(len(events))
        order_rate = sum(order_oks) / len(order_oks)
        p_max_mean = sum(p_max_means) / len(p_max_means)
        p_max_std = (sum((p - p_max_mean) ** 2 for p in p_max_means) / len(p_max_means)) ** 0.5
        return order_rate, p_max_mean, p_max_std, order_oks

    print(f"lambda={lam}, k0={k0}, gamma={gamma}, periode refractaire={refractory_steps} pas, "
          f"{len(seeds)} graines\n")

    rate_simple, pmax_simple, pmax_std_simple, oks_simple = run_scan(
        w_seq_simple, target_labels_simple, 4)
    print(f"Chaine SIMPLE (A->B->C->D, 4 evenements) :")
    print(f"  taux de succes = {rate_simple:.2f}  (detail : {oks_simple})")
    print(f"  <p_max> = {pmax_simple:.4f} +/- {pmax_std_simple:.4f}")

    rate_double, pmax_double, pmax_std_double, oks_double = run_scan(
        w_seq_double, target_labels_double, 8)
    print(f"\nChaine DOUBLEE (A->A->B->B->C->C->D->D, 8 evenements) :")
    print(f"  taux de succes = {rate_double:.2f}  (detail : {oks_double})")
    print(f"  <p_max> = {pmax_double:.4f} +/- {pmax_std_double:.4f}")

    print(f"\n=== Reponse a la question de Gemini ===")
    if rate_double > rate_simple:
        print(f"Le palier de confirmation ELEVE le taux de reussite "
              f"({rate_simple:.2f} -> {rate_double:.2f}).")
    elif rate_double < rate_simple:
        print(f"La multiplication des decisions de Born DEGRADE la chaine "
              f"({rate_simple:.2f} -> {rate_double:.2f}).")
    else:
        print(f"Aucun effet mesurable ({rate_simple:.2f} == {rate_double:.2f}).")

    # figure comparative
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), facecolor=SURFACE)
    ax = axes[0]
    ax.set_facecolor(SURFACE)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=TEXT_SECONDARY)
    ax.bar(["Simple\n(ABCD, 4 evt)", "Doublée\n(AABBCCDD, 8 evt)"],
           [rate_simple, rate_double], color=[BLUE, ORANGE])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(f"taux de succès sur {len(seeds)} graines", color=TEXT_PRIMARY)
    ax.set_title("Taux de traversée complète propre", fontsize=10, color=TEXT_PRIMARY)

    ax2 = axes[1]
    ax2.set_facecolor(SURFACE)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.tick_params(colors=TEXT_SECONDARY)
    ax2.bar(["Simple", "Doublée"], [pmax_simple, pmax_double],
            yerr=[pmax_std_simple, pmax_std_double], color=[BLUE, ORANGE], capsize=5)
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("<p_max> moyen au collapse", color=TEXT_PRIMARY)
    ax2.set_title("Pureté moyenne au collapse", fontsize=10, color=TEXT_PRIMARY)

    fig.suptitle(f"Hypothèse de stabilisation par persistance -- chaîne simple vs doublée "
                 f"(λ={lam.real:.0f}, {len(seeds)} graines)", fontsize=12, color=TEXT_PRIMARY)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    out = "docs/results/fig_measure_b_chaine_doublee_2026-10-11.png"
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print(f"\nSauvegarde : {out}")
