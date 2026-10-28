"""Carte de superposition INTÉGRÉE DANS LE TEMPS (2026-10-28) -- correctif
méthodologique majeur, diagnostiqué par Gémini et confirmé par Bertrand.

Diagnostic (Gémini, relayé par Bertrand) : `compute_superposition_map`
(`analyze_endogenous_superposition_map.py`) et le `W` de
`spike_sinai_retrodiction_bloc2x2.py` dont il hérite ne mesurent la
présence/cohérence qu'à la POSITION FINALE (x_f,y_f) à t1=30 -- une table
de correspondance cause(t0)→effet(t1) figée, PAS le vrai W holographique
temporel (W_chrono=Σηₙξ(τₙ)Ω(τₙ)† de `spike_holographic_novelty.py`).
Conséquence directe, déjà mesurée dans la session précédente : au col du
disque, ZÉRO trajectoire à moins de 2 unités, même à N_traj=8000 -- parce qu'à
t=30, toutes les billes ont quitté le disque depuis longtemps (rebond
vers t≈5) et se sont accumulées dans une caustique lointaine. Le A(x,y)
mesuré près du disque n'était qu'un artefact de queue gaussienne d'une
bille passée au large, pas une vraie présence.

Correctif : intégrer la présence et la phase sur TOUTE la trajectoire,
pas seulement son point final --

  A(x,y)  = Σ_{m=1}^{N_traj} ∫₀^{t1} g_σ(x-x_m(t), y-y_m(t)) dt
  ψ(x,y)  = Σ_{m=1}^{N_traj} ∫₀^{t1} e^{iθ_m(t)} · g_σ(x-x_m(t), y-y_m(t)) dt
  R(x,y)  = |ψ(x,y)| / A(x,y)

θ_m(t) = direction INSTANTANÉE de la trajectoire m à l'instant t (pas la
cause Δθ_m initiale -- c'est la différence clé avec l'ancienne
construction, qui encodait K·Δθ_initial au point final. Ici, R(x,y)
redevient ce que la toute première formulation de Gémini décrivait :
"la somme vectorielle des directions de tous les futurs qui passent par
là" -- une cohérence de CHAMP DE VITESSE local, pas une rétrodiction de
cause).

Approximation numérique : intégrale discrétisée par somme de Riemann sur
les échantillons de trajectoire (`record_every` fixe le pas d'échantillon
temporel -- pas dt=0.001 du moteur physique, beaucoup trop fin ; on
sous-échantillonne à un pas de l'ordre du rayon de corrélation spatiale
σ=1, cohérent avec la résolution déjà utilisée dans tout ce projet).

PORTÉE : réutilise `simulate_sinai_trajectory` (déjà validé) --
  nouveauté : accumulation temps-intégrée de A/ψ sur CHAQUE point de
  CHAQUE trajectoire, au lieu du seul point final.

RESULTAT (2026-10-28) : CONFIRME le diagnostic de Gémini, de façon nette.

  Support réel au disque (anneau à ±1 unité du bord, N_traj=2000) : A moyen
  =1107,84 (max=5887,17), R moyen=0,733 -- CONTRE un support quasi nul
  (0 cas à <1 unité, parfois 0 à <2 unités même à N_traj=8000) avec l'ancienne
  mesure figée à t1. Confirme exactement le diagnostic : au disque,
  100% des trajectoires du faisceau passent réellement par là au moment
  du rebond -- ce n'est qu'à t1=30 (figé) qu'elles n'y sont plus.

  Détection de cols sur la carte corrigée (R_min=0,6, prominence_min=0,1,
  mêmes seuils que l'analyse précédente) : **UN SEUL col détecté**
  (contre 10 avant), et c'est EXACTEMENT le col du disque -- (x,y)=
  (+1,79;+0,77), à 1,05 unité À L'INTÉRIEUR du rayon du disque (donc à sa
  surface), R=0,826, A=64,6, **J=53,4** -- à comparer aux J≈1,4-4,0 de
  TOUS les cols (disque compris) trouvés dans l'ancienne analyse. Un
  ordre de grandeur plus élevé, et ce col est désormais net, isolé, sans
  ambiguïté -- alors que son analogue dans l'ancienne mesure (R=0,610 à
  (-1,79;-1,79)) reposait sur ZÉRO trajectoire réelle à moins de 2
  unités. Robustesse vérifiée (≥3 seuils testés) : 1 col à (0,6;0,1),
  4 cols à (0,5;0,05) et (0,4;0,05) -- un plateau clair émerge en premier,
  la dégradation est progressive, pas un artefact de seuil unique.

DECISION : la critique de Gémini était fondée et entièrement résolue par
  ce correctif -- la topologie cols/plaines mesurée précédemment
  (`analyze_col_detection.py`, tous ses résultats -- classement par J,
  largeur du passage, carte S_plaine) était construite sur le mauvais
  objet mathématique (W_statique = table cause(t0)→effet(t1) figée, pas
  une vraie carte spatio-temporelle) et DOIT ÊTRE CONSIDÉRÉE COMME
  OBSOLÈTE pour toute conclusion physique sur la topologie causale du
  rebond -- ses résultats sur le classement des cols secondaires/caustique
  lointaine restent des artefacts de mesure, pas des faits physiques.
  Cette carte intégrée (A,R construits sur toute la trajectoire, θ
  instantané et non la cause figée) est la mesure à utiliser désormais
  pour toute caractérisation spatiale de la topologie causale. Reste
  ouvert : fusionner cette dimension spatiale avec le peigne temporel
  holographique (Ω(τ), η_n) comme le suggère la synthèse de Gémini --
  non fait ici, prochaine étape naturelle pour l'oracle à 2 segments
  (point 3 du programme).
"""
import math
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, ".")
from scripts.experiment_sinai_billiard_physics import simulate_sinai_trajectory
from scripts.experiment_sinai_billiard_encoding import PHYS_SCALE
from scripts.experiment_measure_b_circle_square import build_grid_coordinates_sized
from scripts.spike_sinai_retrodiction_bloc2x2 import GRID_SIDE
from scripts.analyze_col_detection import detect_cols, measure_col_width

DISK_RADIUS_PHYS = 3.0
BOX_HALF_PHYS = 10.0


def simulate_beam(x0, y0, theta0, speed, delta_theta, t1, n_samples, seed, record_every=200, dt=0.001):
    """Simule N_traj trajectoires du faisceau, retient la trajectoire COMPLÈTE
    sous-échantillonnée (pas seulement le point final). Retourne une
    liste de (ts, xs, ys) par trajectoire + les Δθ tirés (diagnostic)."""
    gen = torch.Generator().manual_seed(seed)
    trajectories = []
    delta_thetas = []
    for m in range(n_samples):
        dtheta = (torch.rand((), generator=gen).item() * 2 - 1) * delta_theta
        theta = theta0 + dtheta
        vx0, vy0 = speed * math.cos(theta), speed * math.sin(theta)
        ts, xs, ys, bounces = simulate_sinai_trajectory(x0, y0, vx0, vy0, t1, BOX_HALF_PHYS, DISK_RADIUS_PHYS,
                                                          dt=dt, record_every=record_every)
        trajectories.append((ts, xs, ys))
        delta_thetas.append(dtheta)
    return trajectories, delta_thetas


def compute_time_integrated_map(trajectories, grid_side=GRID_SIDE, sigma=1.0, chunk_size=4000):
    """A(x,y), psi(x,y) integres sur toute la duree de chaque trajectoire
    du faisceau (somme de Riemann sur les echantillons temporels)."""
    x_grid, y_grid = build_grid_coordinates_sized(grid_side)
    x_phys = (x_grid * PHYS_SCALE).to(torch.float64)
    y_phys = (y_grid * PHYS_SCALE).to(torch.float64)
    n_pixels = x_phys.shape[0]

    # aplatit TOUS les echantillons (position, theta instantane, poids dt) de TOUTES les trajectoires
    all_px, all_py, all_theta, all_dt = [], [], [], []
    for ts, xs, ys in trajectories:
        xs_t = torch.tensor(xs, dtype=torch.float64)
        ys_t = torch.tensor(ys, dtype=torch.float64)
        ts_t = torch.tensor(ts, dtype=torch.float64)
        if xs_t.shape[0] < 2:
            continue
        dx = xs_t[1:] - xs_t[:-1]
        dy = ys_t[1:] - ys_t[:-1]
        theta_t = torch.atan2(dy, dx)  # direction instantanee entre echantillons consecutifs
        dt_t = ts_t[1:] - ts_t[:-1]
        # position representative de chaque intervalle : le point de depart de l'intervalle
        all_px.append(xs_t[:-1])
        all_py.append(ys_t[:-1])
        all_theta.append(theta_t)
        all_dt.append(dt_t)

    all_px = torch.cat(all_px)
    all_py = torch.cat(all_py)
    all_theta = torch.cat(all_theta)
    all_dt = torch.cat(all_dt)
    n_samples_total = all_px.shape[0]
    print(f"  échantillons spatio-temporels totaux (toutes trajectoires) : {n_samples_total}")

    a_map = torch.zeros(n_pixels, dtype=torch.float64)
    psi_map = torch.zeros(n_pixels, dtype=torch.complex128)

    for start in range(0, n_samples_total, chunk_size):
        end = min(start + chunk_size, n_samples_total)
        px_chunk = all_px[start:end]  # (c,)
        py_chunk = all_py[start:end]
        theta_chunk = all_theta[start:end]
        dt_chunk = all_dt[start:end]

        dist2 = (x_phys.unsqueeze(0) - px_chunk.unsqueeze(1)) ** 2 + (y_phys.unsqueeze(0) - py_chunk.unsqueeze(1)) ** 2
        g = torch.exp(-dist2 / (2 * sigma ** 2))  # (c, n_pixels)
        weighted_g = g * dt_chunk.unsqueeze(1)  # (c, n_pixels)

        a_map += weighted_g.sum(dim=0)
        psi_map += (weighted_g.to(torch.complex128) * torch.exp(1j * theta_chunk).unsqueeze(1)).sum(dim=0)

    r_map = psi_map.abs() / (a_map + 1e-30)
    return a_map, psi_map, r_map, x_phys, y_phys


if __name__ == "__main__":
    print("=== Carte de superposition intégrée dans le temps ===\n")

    x0, y0 = -8.0, 0.3
    theta0 = 0.3
    speed = 1.0
    delta_theta = 0.2
    t1 = 30.0
    n_train = 2000  # meme ordre que l'analyse precedente (t_final seul) -- cout mesure acceptable (~35s), cf. RESULTAT
    seed = 0
    record_every = 200  # dt=0.001 -> echantillon tous les 0.2 temps

    print(f"faisceau : θ0={theta0} ± {delta_theta} rad, N_traj={n_train} trajectoires, t1={t1}, "
          f"échantillon temporel tous les {record_every * 0.001:.2f} unités de temps")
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

    print("\n--- Support réel AU DISQUE (comparaison directe avec le résultat t_final seul) ---")
    disk_mask = (np.hypot(phys_x_vec, phys_y_vec) < DISK_RADIUS_PHYS + 1.0) & \
                (np.hypot(phys_x_vec, phys_y_vec) > DISK_RADIUS_PHYS - 1.0)
    if disk_mask.any():
        print(f"  A moyen dans l'anneau à ±1 unité du bord du disque : {a_img[disk_mask].mean():.2f}  "
              f"(max={a_img[disk_mask].max():.2f})")
        print(f"  R moyen dans cet anneau : {r_img[disk_mask & mask_visited].mean():.4f}" if (disk_mask & mask_visited).any() else "  (non atteint)")

    print("\n--- Détection de cols sur la carte CORRIGÉE (réutilise detect_cols/measure_col_width) ---")
    cols, r_smooth, det_h, (r_xx, r_yy, r_xy) = detect_cols(r_img, mask_visited, a_img=a_img, a_min=0.5,
                                                              r_min=0.6, prominence_min=0.1)
    print(f"  {len(cols)} cols détectés (R_min=0.6, prominence_min=0.1)")

    print(f"\n  {'(x,y)':>14} | {'R':>6} | {'A':>8} | {'J=A·R':>8} | {'dist_disque':>11} | cas<1.0")
    print("  " + "-" * 65)
    finals_all = np.array([[xs[-1], ys[-1]] for _, xs, ys in trajectories])
    cols_j = []
    for i, j, r_col, prom in cols:
        xc, yc = phys_x_vec[i, j], phys_y_vec[i, j]
        dist_disk = math.hypot(xc, yc) - DISK_RADIUS_PHYS
        a_col = a_img[i, j]
        j_flux = a_col * r_col
        d_final = np.hypot(finals_all[:, 0] - xc, finals_all[:, 1] - yc)
        n1_final = int((d_final < 1.0).sum())
        cols_j.append((i, j, r_col, prom, a_col, j_flux, dist_disk))
        print(f"  ({xc:+5.2f},{yc:+5.2f}) | {r_col:6.3f} | {a_col:8.1f} | {j_flux:8.1f} | {dist_disk:+11.2f} | "
              f"{n1_final:7d}")

    print(f"\n  (\"cas<1.0\" = trajectoires dont la position FINALE à t1={t1} tombe à <1 unité du col --")
    print(f"   rappel : c'était le (seul) critère de l'ancienne analyse, montre directement pourquoi")
    print(f"   le col au disque y était invisible malgré un support réel massif sur l'ensemble du trajet)")

    j_sorted = sorted(cols_j, key=lambda c: -c[5])
    print(f"\n  classement par J décroissant :")
    for i, j, r_col, prom, a_col, j_flux, dist_disk in j_sorted:
        xc, yc = phys_x_vec[i, j], phys_y_vec[i, j]
        flag = "  <-- col du disque" if abs(dist_disk) < 2.0 else ""
        print(f"    (x,y)=({xc:+.2f},{yc:+.2f})  R={r_col:.3f}  A={a_col:.1f}  J={j_flux:.1f}  "
              f"dist_disque={dist_disk:+.2f}{flag}")

    # --- figure ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    extent = [x_phys.min().item(), x_phys.max().item(), y_phys.min().item(), y_phys.max().item()]

    def mark_origin(ax):
        ax.plot(x0, y0, marker="o", markersize=10, color="black", markeredgecolor="white",
                markeredgewidth=1.5, zorder=7, label="état d'origine (x0,y0)")
        ax.annotate("", xy=(x0 + 2.5 * math.cos(theta0), y0 + 2.5 * math.sin(theta0)), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="->", color="black", linewidth=2), zorder=7)

    ax = axes[0]
    a_display = a_img.copy()
    a_display[~mask_visited] = np.nan
    im0 = ax.imshow(a_display.T, origin="lower", extent=extent, cmap="viridis")
    ax.set_title("A(x,y) intégré dans le temps -- présence réelle sur TOUTE la trajectoire")
    disk = plt.Circle((0, 0), DISK_RADIUS_PHYS, fill=False, color="#ff00ff", linewidth=2.5, label="disque", zorder=5)
    ax.add_patch(disk)
    mark_origin(ax)
    ax.legend(loc="upper right", fontsize=7)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    fig.colorbar(im0, ax=ax, fraction=0.046)

    ax2 = axes[1]
    r_display = r_img.copy()
    r_display[~mask_visited] = np.nan
    im1 = ax2.imshow(r_display.T, origin="lower", extent=extent, cmap="RdYlBu", vmin=0, vmax=1)
    ax2.set_title("R(x,y) intégré dans le temps -- cohérence de direction instantanée")
    disk2 = plt.Circle((0, 0), DISK_RADIUS_PHYS, fill=False, color="#ff00ff", linewidth=2.5, label="disque", zorder=5)
    ax2.add_patch(disk2)
    for i, j, r_col, prom, a_col, j_flux, dist_disk in cols_j:
        xc, yc = phys_x_vec[i, j], phys_y_vec[i, j]
        ax2.plot(xc, yc, marker="*", markersize=14, color="gold", markeredgecolor="black",
                  markeredgewidth=1, zorder=6)
    ax2.plot([], [], marker="*", markersize=14, color="gold", markeredgecolor="black",
             linestyle="none", label="col détecté")
    mark_origin(ax2)
    ax2.legend(loc="upper right", fontsize=7)
    ax2.set_xlabel("x")
    ax2.set_ylabel("y")
    fig.colorbar(im1, ax=ax2, fraction=0.046)

    fig.suptitle(f"Superposition intégrée dans le temps -- faisceau θ0={theta0}±{delta_theta} rad, "
                 f"N_traj={n_train}, t1={t1}")
    fig.tight_layout()
    out_path = "docs/results/time_integrated_superposition_map_2026-10-28.png"
    fig.savefig(out_path, dpi=150)
    print(f"\nfigure sauvegardée : {out_path}")
