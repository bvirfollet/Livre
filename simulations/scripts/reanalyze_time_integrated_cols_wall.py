"""Troisième exemple (2026-10-28), demandé par Bertrand : faisceau tiré en
direction d'une PAROI (pas le disque) en premier contact, avec un temps
final t1 plus long -- pour voir si la topologie cols/plaines capture
aussi les rebonds muraux, pas seulement le disque, et comment elle se
comporte sur un horizon temporel plus riche (plusieurs rebonds, mur ET
disque).

Même principe que `reanalyze_time_integrated_cols.py` : réutilise
`simulate_beam`/`compute_time_integrated_map`
(`analyze_time_integrated_superposition_map.py`) et `detect_cols`/
`measure_col_width` (`analyze_col_detection.py`) SANS MODIFICATION.

Position de départ choisie et vérifiée au préalable (simulation directe,
résolution fine dt=0.001, détection d'événements par saut de direction) :
(x0,y0,θ0)=(-8,-8,1.4) -- quasi tout droit vers le haut depuis le coin
bas-gauche. Séquence d'événements réelle sur la trajectoire centrale
(Δθ=0) jusqu'à t1=60 :
  t=18,26  mur du HAUT   (y=10)
  t=38,56  mur du BAS    (y=-10)
  t=45,67  DISQUE        (r=3,00)
  t=52,68  mur du BAS    (y=-10)
  t=59,68  DISQUE        (r=3,00, juste avant t1)
Premier contact confirmé = un mur, PAS le disque -- conforme à la
demande. t1=60 (contre 30 précédemment) laisse le temps à 2 rebonds
muraux ET 2 rebonds sur le disque de se produire avant la coupure.

PORTÉE : aucune nouveauté de méthode -- nouvelle géométrie + t1 plus
  long seulement.

RESULTAT (2026-10-28) : effondrement net de la cohérence globale, cohérent
  avec la sensibilité chaotique déjà quantifiée dans ce projet (divergence
  ×1,25 puis ×20,8 entre 2 et 3 rebonds sur le disque, pour dθ=1e-5).

  - R médian sur les pixels atteints : 0,244 -- contre 0,63 (1er exemple,
    t1=30, 1 rebond) et 0,63 également (2e exemple, t1=30). Avec 4
    événements de rebond (2 murs + 2 disque) avant t1=60, la cohérence
    du faisceau s'est effondrée presque partout -- la carte est
    dominée par le rouge/orange (R<0,4).
  - UN SEUL col significatif détecté (R_min=0,6) : (+8,97;-1,79), R=0,627,
    A=178,7, J=112,0 -- collé au MUR DROIT (dist_mur=1,03), PAS au disque
    (dist_disque=6,15). C'est la seule poche de cohérence résiduelle sur
    toute la carte (visible comme la seule tache bleue dans R(x,y)).
  - S_plaine révèle une structure DIFFÉRENTE des deux exemples précédents :
    pas une tache localisée près d'un obstacle, mais une large BANDE
    verticale de carrefour massif (S_plaine jusqu'à 4721) juste à droite
    du point de départ -- la divergence géométrique du faisceau
    (Δθ=0,2 rad sur un trajet quasi vertical de 18 unités avant le
    premier mur) domine ici, avant même tout rebond. Cohérent avec
    l'observation déjà faite sur le 2e exemple (la divergence précoce du
    faisceau peut porter plus de "carrefour" que les obstacles eux-mêmes).

DECISION : les méthodes restent réutilisables sans modification sur un
  horizon temporel long et une géométrie à rebonds mixtes (mur+disque).
  Résultat physiquement cohérent avec le reste du projet : au-delà de
  quelques rebonds, le chaos efface la quasi-totalité de la structure
  cols/plaines, ne laissant qu'une poche résiduelle de cohérence (ici
  près d'un mur, pas du disque) -- confirme, sous un angle différent,
  la même limite de prévisibilité déjà rencontrée dans Spike B (oracle
  bidirectionnel, horizon t1≈10 comme limite pratique).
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
    print("=== Ré-analyse cols/largeur/plaines -- 3e exemple : tir vers un mur, t1 long ===\n")

    x0, y0 = -8.0, -8.0
    theta0 = 1.4
    speed = 1.0
    delta_theta = 0.2
    t1 = 60.0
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

    print("\n--- Détection de cols (règle des ≥3 tentatives) ---")
    for r_min, prominence_min in [(0.6, 0.1), (0.5, 0.05), (0.7, 0.15)]:
        cols_test, _, _, _ = detect_cols(r_img, mask_visited, a_img=a_img, a_min=0.5,
                                          r_min=r_min, prominence_min=prominence_min)
        print(f"  R_min={r_min} prominence_min={prominence_min} : {len(cols_test)} cols retenus")

    cols, r_smooth, det_h, (r_xx, r_yy, r_xy) = detect_cols(r_img, mask_visited, a_img=a_img, a_min=0.5,
                                                             r_min=0.6, prominence_min=0.1)
    print(f"\n--- {len(cols)} cols retenus (R_min=0.6, prominence_min=0.1) ---")

    print("\n--- Largeur du passage ---")
    cols_full = []
    for i, j, r_col, prom in cols:
        l_narrow, l_wide, angle, is_open = measure_col_width(r_smooth, mask_visited, i, j, r_xx, r_yy, r_xy, prom)
        a_col = a_img[i, j]
        j_flux = a_col * r_col
        xc, yc = phys_x_vec[i, j], phys_y_vec[i, j]
        dist_disk = math.hypot(xc, yc) - DISK_RADIUS_PHYS
        dist_wall = 10.0 - max(abs(xc), abs(yc))
        cols_full.append((i, j, r_col, prom, a_col, j_flux, l_narrow * PHYS_SCALE, l_wide * PHYS_SCALE,
                           angle, is_open, dist_disk, dist_wall))

    print(f"\n{'(x,y)':>14} | {'R':>6} | {'A':>9} | {'J=A·R':>8} | {'largeur':>8} | {'dist_disque':>11} | {'dist_mur':>8}")
    print("-" * 85)
    for i, j, r_col, prom, a_col, j_flux, l_narrow, l_wide, angle, is_open, dist_disk, dist_wall in \
            sorted(cols_full, key=lambda c: -c[5]):
        xc, yc = phys_x_vec[i, j], phys_y_vec[i, j]
        flag = " (ouvert)" if is_open else ""
        print(f"({xc:+5.2f},{yc:+5.2f}) | {r_col:6.3f} | {a_col:9.1f} | {j_flux:8.1f} | "
              f"{l_narrow:6.2f}{flag} | {dist_disk:+11.2f} | {dist_wall:+8.2f}")

    print("\n--- Carte des plaines S_plaine(x,y)=A·(1-R²) ---")
    s_plaine = a_img * (1 - r_img ** 2)
    s_plaine_visited = s_plaine[mask_visited]
    print(f"  S_plaine sur pixels atteints : min={s_plaine_visited.min():.2f} max={s_plaine_visited.max():.2f} "
          f"médiane={np.median(s_plaine_visited):.2f}")
    idx_max_plaine = np.unravel_index(np.argmax(s_plaine), s_plaine.shape)
    print(f"  carrefour le plus massif : (x,y)=({phys_x_vec[idx_max_plaine]:+.2f},"
          f"{phys_y_vec[idx_max_plaine]:+.2f})  S_plaine={s_plaine[idx_max_plaine]:.2f}  "
          f"A={a_img[idx_max_plaine]:.2f}  R={r_img[idx_max_plaine]:.3f}")

    # --- figure (meme gabarit 2x2) ---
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
    for i, j, r_col, prom, a_col, j_flux, l_narrow, l_wide, angle, is_open, dist_disk, dist_wall in cols_full:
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

    fig.suptitle(f"Topologie cols/plaines (3e exemple, tir vers mur, t1 long) -- (x0,y0)=({x0},{y0}) "
                 f"θ0={theta0}±{delta_theta} rad, N_traj={n_train}, t1={t1}")
    fig.tight_layout()
    out_path = "docs/results/reanalyze_time_integrated_cols_wall_2026-10-28.png"
    fig.savefig(out_path, dpi=150)
    print(f"\nfigure sauvegardée : {out_path}")
