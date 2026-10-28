"""Ré-association des analyses cols/largeur/plaines sur la carte CORRIGÉE
(intégrée dans le temps), sur une NOUVELLE position de départ (2026-10-28).

Précision de Bertrand, actée explicitement : le classement par flux
J=A·R, la mesure de largeur du passage (`measure_col_width`) et la carte
des plaines S_plaine=A·(1-R²) sont des MÉTHODES VALIDES -- seule la carte
d'entrée A(x,y)/R(x,y) de `analyze_col_detection.py` était mal construite
(position finale figée à t1, pas intégrée sur la trajectoire, cf.
diagnostic de Gémini et `analyze_time_integrated_superposition_map.py`).
Ne pas mélanger les deux : ce script réutilise `detect_cols`,
`measure_col_width` (import direct, aucune réécriture) et les formules
J/S_plaine déjà validées, appliqués cette fois à la carte intégrée dans
le temps.

Nouvelle position de départ (différente de (x0,y0,θ0)=(-8,0.3,0.3) utilisé
jusqu'ici) : (x0,y0,θ0)=(-8,-2.5,0.45) -- approche par le bas, un seul
rebond sur le disque vérifié au préalable (bounces=1, simulation directe).
Objectif : vérifier que le résultat précédent (un seul col net, dominant,
exactement au disque) n'est pas spécifique à la géométrie de lancement
testée la première fois.

PORTÉE : réutilise entièrement `simulate_beam`/`compute_time_integrated_map`
  (`analyze_time_integrated_superposition_map.py`) et `detect_cols`/
  `measure_col_width` (`analyze_col_detection.py`) -- nouveauté : rien
  côté méthode, seulement la position de départ et le ré-assemblage.

RESULTAT (2026-10-28) : 2 cols détectés (R_min=0,6, prominence_min=0,1),
  un résultat DIFFÉRENT de la première position de départ -- pas une
  simple reproduction, ce qui est sain (chaque géométrie de faisceau a sa
  propre topologie causale, rien ne garantissait un résultat identique).

  - (x,y)=(+4,36;+2,82), R=0,954, A=84,0, **J=80,2**, à 2,19 unités du
    bord du disque -- le col lié au disque est bien retrouvé, à la
    frontière visible entre la zone balistique cohérente (bleu) et la
    zone de dispersion post-rebond (rouge, qui enveloppe le disque côté
    haut-gauche sur cette géométrie). Contrairement à la première
    position (col EXACTEMENT à la surface), ici il est légèrement en
    retrait (2,19 unité) -- cohérent avec un angle d'approche différent.
  - (x,y)=(-2,31;-8,97), R=0,843, A=421,1, **J=355,0** -- plus de 4x le
    flux du col lié au disque, et c'est CELUI-LÀ le dominant par J sur
    cette géométrie. Il est loin du disque (6,27 unités) et coïncide
    avec la zone de forte divergence précoce du faisceau, visible dès
    le départ sur la carte S_plaine (carrefour massif juste après le
    lancer, S_plaine=6549,98 à (-4,36;-0,77), A=7395 -- bien avant tout
    contact avec le disque). Lecture probable (pas vérifiée en détail
    ici) : une fraction du faisceau diverge tôt (rebond sur un mur de la
    boîte, ou simplement l'ouverture angulaire Δθ=0,2 rad qui s'étale
    naturellement sur une grande distance avant le disque) -- un
    phénomène distinct du rebond sur le disque lui-même, mais qui
    produit aussi un vrai "col" au sens géométrique.

DECISION : les méthodes (détection par hessienne, J=A·R, largeur,
  S_plaine) sont confirmées réutilisables SANS MODIFICATION sur une
  nouvelle géométrie -- aucun changement de code, seulement une nouvelle
  position de départ. Elles continuent à retrouver le col du disque de
  façon fiable (support réel, A=84 contre un support quasi nul avec
  l'ancienne mesure figée), mais révèlent ici qu'il N'EST PAS
  systématiquement le flux dominant -- un phénomène de divergence
  précoce du faisceau (avant même le disque) peut porter un flux causal
  plus massif. Pas une contradiction avec le résultat précédent (chaque
  géométrie a sa propre topologie), mais un rappel : le classement par J
  répond à "où le flux causal est-il le plus massif", pas à "où est le
  rebond" -- deux questions reliées mais distinctes, à ne pas confondre
  pour la suite du programme de recherche.
"""
import math
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, ".")
from scripts.spike_sinai_retrodiction_bloc2x2 import GRID_SIDE
from scripts.experiment_sinai_billiard_encoding import PHYS_SCALE
from scripts.analyze_time_integrated_superposition_map import (
    simulate_beam, compute_time_integrated_map, DISK_RADIUS_PHYS,
)
from scripts.analyze_col_detection import detect_cols, measure_col_width

if __name__ == "__main__":
    print("=== Ré-analyse cols/largeur/plaines sur carte intégrée -- nouvelle position de départ ===\n")

    x0, y0 = -8.0, -2.5
    theta0 = 0.45
    speed = 1.0
    delta_theta = 0.2
    t1 = 30.0
    n_train = 2000
    seed = 0
    record_every = 200

    print(f"faisceau : (x0,y0)=({x0},{y0})  θ0={theta0} ± {delta_theta} rad, N_traj={n_train}, t1={t1}")
    trajectories, delta_thetas = simulate_beam(x0, y0, theta0, speed, delta_theta, t1, n_train, seed,
                                                record_every=record_every)

    a_map, psi_map, r_map, x_phys, y_phys = compute_time_integrated_map(trajectories)

    side = GRID_SIDE
    a_img = a_map.reshape(side, side).numpy()
    r_img = r_map.reshape(side, side).numpy()
    mask_visited = a_img > a_img.max() * 0.01
    phys_x_vec = x_phys.reshape(side, side).numpy()
    phys_y_vec = y_phys.reshape(side, side).numpy()

    print(f"\npixels atteints : {mask_visited.sum()} / {side * side}")
    r_visited = r_img[mask_visited]
    print(f"R sur pixels atteints : min={r_visited.min():.4f} max={r_visited.max():.4f} "
          f"médiane={np.median(r_visited):.4f}")

    print("\n--- Détection de cols (R_min=0.6, prominence_min=0.1, a_min=0.5, règle des ≥3 tentatives) ---")
    for r_min, prominence_min in [(0.6, 0.1), (0.5, 0.05), (0.7, 0.15)]:
        cols_test, _, _, _ = detect_cols(r_img, mask_visited, a_img=a_img, a_min=0.5,
                                          r_min=r_min, prominence_min=prominence_min)
        print(f"  R_min={r_min} prominence_min={prominence_min} : {len(cols_test)} cols retenus")

    cols, r_smooth, det_h, (r_xx, r_yy, r_xy) = detect_cols(r_img, mask_visited, a_img=a_img, a_min=0.5,
                                                             r_min=0.6, prominence_min=0.1)
    print(f"\n--- {len(cols)} cols retenus (R_min=0.6, prominence_min=0.1) ---")

    print("\n--- Largeur du passage (mi-prominence, measure_col_width réutilisée telle quelle) ---")
    cols_full = []
    for i, j, r_col, prom in cols:
        l_narrow, l_wide, angle, is_open = measure_col_width(r_smooth, mask_visited, i, j, r_xx, r_yy, r_xy, prom)
        a_col = a_img[i, j]
        j_flux = a_col * r_col
        xc, yc = phys_x_vec[i, j], phys_y_vec[i, j]
        dist_disk = math.hypot(xc, yc) - DISK_RADIUS_PHYS
        cols_full.append((i, j, r_col, prom, a_col, j_flux, l_narrow * PHYS_SCALE, l_wide * PHYS_SCALE, angle, is_open, dist_disk))

    print(f"\n{'(x,y)':>14} | {'R':>6} | {'A':>9} | {'J=A·R':>8} | {'largeur':>8} | {'dist_disque':>11}")
    print("-" * 70)
    for i, j, r_col, prom, a_col, j_flux, l_narrow, l_wide, angle, is_open, dist_disk in \
            sorted(cols_full, key=lambda c: -c[5]):
        xc, yc = phys_x_vec[i, j], phys_y_vec[i, j]
        flag = " (ouvert)" if is_open else ""
        print(f"({xc:+5.2f},{yc:+5.2f}) | {r_col:6.3f} | {a_col:9.1f} | {j_flux:8.1f} | "
              f"{l_narrow:6.2f}{flag} | {dist_disk:+11.2f}")

    print("\n--- Carte des plaines S_plaine(x,y)=A·(1-R²) ---")
    s_plaine = a_img * (1 - r_img ** 2)
    s_plaine_visited = s_plaine[mask_visited]
    print(f"  S_plaine sur pixels atteints : min={s_plaine_visited.min():.2f} max={s_plaine_visited.max():.2f} "
          f"médiane={np.median(s_plaine_visited):.2f}")
    idx_max_plaine = np.unravel_index(np.argmax(s_plaine), s_plaine.shape)
    print(f"  carrefour le plus massif : (x,y)=({phys_x_vec[idx_max_plaine]:+.2f},"
          f"{phys_y_vec[idx_max_plaine]:+.2f})  S_plaine={s_plaine[idx_max_plaine]:.2f}  "
          f"A={a_img[idx_max_plaine]:.2f}  R={r_img[idx_max_plaine]:.3f}")

    # --- figure (meme gabarit 2x2 que analyze_col_detection.py) ---
    fig, axes = plt.subplots(2, 2, figsize=(13, 12))
    extent = [x_phys.min().item(), x_phys.max().item(), y_phys.min().item(), y_phys.max().item()]

    def mark_origin(ax):
        ax.plot(x0, y0, marker="o", markersize=10, color="black", markeredgecolor="white",
                markeredgewidth=1.5, zorder=7, label="état d'origine (x0,y0)")
        ax.annotate("", xy=(x0 + 2.5 * math.cos(theta0), y0 + 2.5 * math.sin(theta0)), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="->", color="black", linewidth=2), zorder=7)

    ax = axes[0, 0]
    r_display = r_img.copy()
    r_display[~mask_visited] = np.nan
    im0 = ax.imshow(r_display.T, origin="lower", extent=extent, cmap="RdYlBu", vmin=0, vmax=1)
    ax.set_title("R(x,y) intégré -- cols détectés + largeur du passage")
    disk = plt.Circle((0, 0), DISK_RADIUS_PHYS, fill=False, color="#ff00ff", linewidth=2.5, label="disque", zorder=5)
    ax.add_patch(disk)
    for i, j, r_col, prom, a_col, j_flux, l_narrow, l_wide, angle, is_open, dist_disk in cols_full:
        xc, yc = phys_x_vec[i, j], phys_y_vec[i, j]
        ax.plot(xc, yc, marker="*", markersize=18, color="gold", markeredgecolor="black",
                markeredgewidth=1, zorder=6)
        dx, dy = math.cos(angle) * l_narrow / 2, math.sin(angle) * l_narrow / 2
        style = ":" if is_open else "-"
        ax.plot([xc - dx, xc + dx], [yc - dy, yc + dy], color="lime", linewidth=2.5, linestyle=style, zorder=6)
    ax.plot([], [], marker="*", markersize=14, color="gold", markeredgecolor="black",
             linestyle="none", label="col détecté")
    ax.plot([], [], color="lime", linewidth=2.5, label="largeur du passage")
    mark_origin(ax)
    ax.legend(loc="upper right", fontsize=7)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    fig.colorbar(im0, ax=ax, fraction=0.046)

    ax2 = axes[0, 1]
    det_display = det_h.copy()
    det_display[~mask_visited] = np.nan
    im1 = ax2.imshow(det_display.T, origin="lower", extent=extent, cmap="PuOr",
                      vmin=-np.nanmax(np.abs(det_display)), vmax=np.nanmax(np.abs(det_display)))
    ax2.set_title("det(Hessienne de R) -- négatif = point-selle")
    disk2 = plt.Circle((0, 0), DISK_RADIUS_PHYS, fill=False, color="#00ff00", linewidth=2.5, label="disque", zorder=5)
    ax2.add_patch(disk2)
    mark_origin(ax2)
    ax2.legend(loc="upper right", fontsize=7)
    ax2.set_xlabel("x")
    ax2.set_ylabel("y")
    fig.colorbar(im1, ax=ax2, fraction=0.046)

    ax3 = axes[1, 0]
    a_display = a_img.copy()
    a_display[~mask_visited] = np.nan
    im2 = ax3.imshow(a_display.T, origin="lower", extent=extent, cmap="viridis")
    ax3.set_title("A(x,y) intégré -- présence réelle sur toute la trajectoire")
    disk3 = plt.Circle((0, 0), DISK_RADIUS_PHYS, fill=False, color="#ff00ff", linewidth=2.5, label="disque", zorder=5)
    ax3.add_patch(disk3)
    mark_origin(ax3)
    ax3.legend(loc="upper right", fontsize=7)
    ax3.set_xlabel("x")
    ax3.set_ylabel("y")
    fig.colorbar(im2, ax=ax3, fraction=0.046)

    ax4 = axes[1, 1]
    s_display = s_plaine.copy()
    s_display[~mask_visited] = np.nan
    im3 = ax4.imshow(s_display.T, origin="lower", extent=extent, cmap="inferno")
    ax4.set_title("S_plaine(x,y)=A·(1-R²) -- carrefours de redistribution")
    disk4 = plt.Circle((0, 0), DISK_RADIUS_PHYS, fill=False, color="#00ffff", linewidth=2.5, label="disque", zorder=5)
    ax4.add_patch(disk4)
    mark_origin(ax4)
    ax4.legend(loc="upper right", fontsize=7)
    ax4.set_xlabel("x")
    ax4.set_ylabel("y")
    fig.colorbar(im3, ax=ax4, fraction=0.046)

    fig.suptitle(f"Topologie cols/plaines (carte intégrée) -- (x0,y0)=({x0},{y0}) θ0={theta0}±{delta_theta} rad, "
                 f"N_traj={n_train}, t1={t1}")
    fig.tight_layout()
    out_path = "docs/results/reanalyze_time_integrated_cols_2026-10-28.png"
    fig.savefig(out_path, dpi=150)
    print(f"\nfigure sauvegardée : {out_path}")
