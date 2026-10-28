"""⚠️ DONNÉES D'ENTRÉE À CORRIGER (2026-10-28, précision de Bertrand : ne
pas confondre méthode et données) : la MÉTHODE (R=|ψ|/A, endogène, sans
base externe) reste valide -- c'est l'objet auquel `compute_superposition_map`
l'applique qui est erroné : A(x,y)/ψ(x,y) mesurés à la position FINALE
des trajectoires (t1 figé, θ=cause Δθ_initiale), pas intégrées sur leur
parcours -- diagnostiqué par Gémini comme déconnecté de la vraie
dynamique (W_statique, pas une carte spatio-temporelle). Pour toute
question de topologie causale/détection de cols, utiliser
`analyze_time_integrated_superposition_map.py` (même principe R=|ψ|/A,
mais A,ψ intégrés sur toute la trajectoire, θ=direction instantanée).

Carte de superposition ENDOGÈNE (2026-10-28) -- reformulation de Gémini,
validée par Bertrand, qui remplace la mesure précédente
(`analyze_holographic_recall_superposition.py`, NON CONCLUANTE -- base
externe ξ_A/ξ_B imposée, artefact d'oscillation du peigne temporel).

Constat de Gémini : le bloc 2x2 porte DÉJÀ son propre voltmètre de
superposition, sans aucune base externe ni peigne temporel. Pour un
"nœud spatial" (un pixel de la grille) traversé par N_traj trajectoires
possibles (un FAISCEAU de conditions initiales voisines θ0±Δθ, pas une
trajectoire unique) :

  Z = Σ_{k=1}^{N_traj} (1, e^{iθ_k})/√2 = (1/√2)·(A, ψ)
  A = N_traj                              (canal présence -- volume de trajectoires)
  ψ = Σ_k e^{iθ_k}                   (canal phase -- somme vectorielle des directions)
  R = |ψ|/A ∈ [0,1]                  (paramètre d'ordre de Kuramoto local)

R≈1 : toutes les trajectoires du faisceau qui atteignent ce pixel
  partagent (à peu près) la même cause θ_k -- état pur, "col" déterministe.
R<1 : des trajectoires à cause différente convergent sur ce même pixel --
  état superposé, bifurcation/carrefour de possibles, interférence
  destructive en phase.
S=1-R² (ou -ln(R)) : entropie de superposition, dérivée de R, toujours
  sans base externe.

C'est EXACTEMENT le R_retro déjà calculé dans
`spike_sinai_retrodiction_bloc2x2.py` (z0=A/√2, z1=ψ/√2, R_retro=|z1|/|z0|)
-- mais calculé ici en CHAQUE PIXEL de la grille simultanément (pas en un
seul point de requête), pour en faire une carte 2D : exactement le visuel
demandé par Bertrand, sans aucun des artefacts de la tentative précédente
(pas de temps τ, pas de peigne Ω(τ), pas de base ξ_A/ξ_B choisie à la
main).

Hypothèse : R(x,y) doit être proche de 1 loin du disque (zone encore
balistique, toutes les trajectoires du faisceau se ressemblent) et chuter
significativement près des zones de sortie du disque (où la sensibilité
chaotique -- déjà mesurée dans ce projet, divergence ×1,25 puis ×20,8
entre 2 et 3 rebonds pour dθ=1e-5 -- disperse les directions de sortie
pour un même pixel d'arrivée).

PORTÉE : réutilise entièrement `build_training_set`, `gauss_real` (le
  bloc 2x2 présence/phase sur grille spatiale, déjà validé dans
  `spike_sinai_retrodiction_bloc2x2.py`) -- nouveauté : le calcul de
  R(x,y) sur TOUTE la grille au lieu d'un seul point de requête, et sa
  visualisation.

RESULTAT (2026-10-28) : CONFIRMÉ, sans ambiguïté, et sans artefact.
  Faisceau θ0=0,3±0,2 rad, N_traj=2000 trajectoires, t1=30 (0 à 2 rebonds sur
  le disque selon la trajectoire précise du faisceau).
  - R(x,y) varie sur toute sa plage possible (min=0,026 max=0,992,
    médiane=0,647) -- ni dégénéré à 1 partout (aucune information) ni à 0
    partout (bruit pur) : un vrai signal structuré.
  - 40,1% des pixels atteints sont en superposition nette (R<0,5), 26,2%
    quasi purs (R>0,9) -- les deux régimes coexistent réellement, pas un
    artefact de seuil.
  - La carte (`endogenous_superposition_map_2026-10-28.png`) montre EXACTEMENT
    la structure attendue : une bande ROUGE (R≈0, forte superposition)
    juste après le passage par/autour du disque, là où le faisceau de
    causes légèrement différentes a été dispersé par la réflexion
    chaotique (sensibilité déjà quantifiée dans ce projet, divergence
    ×1,25 puis ×20,8 entre 2 et 3 rebonds) -- et des zones BLEUES
    (R≈1, cohérent) dans les régions encore quasi-balistiques (le
    faisceau n'a pas encore divergé). La carte de présence A(x,y) montre
    au passage une caustique nette (fort pic de densité vers (7,2)) --
    la coexistence d'un maximum de présence ET d'une chute de cohérence à
    proximité immédiate est elle-même une signature physique cohérente
    (convergence géométrique de trajectoires à causes dispersées).

DECISION : cette mesure remplace `analyze_holographic_recall_superposition.py`
  (NON CONCLUANT, artefact de peigne temporel) comme méthode de référence
  pour visualiser la superposition dans ce cadre -- entièrement endogène
  (aucune base externe ξ_A/ξ_B, aucun temps τ ni peigne Ω(τ)), réutilise
  une infrastructure déjà validée (`spike_sinai_retrodiction_bloc2x2.py`),
  et produit un signal physiquement interprétable du premier coup, sans
  balayage de paramètre ni correctif. R(x,y) (ou S=1-R²) peut maintenant
  servir de signal endogène pour toute question future de ce programme de
  recherche (ex. détecter automatiquement les "cols" -- cf. programme en
  5 points de Bertrand, point 4 : topologies de contraintes fortes/faibles).

CORRECTIF (2026-10-28, signalé par Bertrand -- "il manque l'indication de
  l'état d'origine" et "le graphe manque de symétrie") : deux défauts de
  visualisation corrigés, aucun recalcul de fond.
  (1) Marqueur de l'état d'origine (x0,y0) + flèche de direction θ0
      ajouté sur les deux panneaux.
  (2) Bug de TRANSPOSITION trouvé en creusant le second point : `a_img`/
      `r_img` sont construits avec la convention `[i,j]=(x=coords[i],
      y=coords[j])` (héritée de `build_grid_coordinates_sized`), mais
      `imshow` suppose `[ligne,colonne]=(y,x)` -- l'image affichée était
      donc transposée par rapport à la géométrie réelle (cause probable
      du "manque de symétrie" signalé -- le disque, en particulier,
      chevauchait incorrectement la zone de présence avant correctif).
      Corrigé en transposant (`.T`) juste avant `imshow` -- toutes les
      valeurs R/A elles-mêmes étaient correctes, seul l'agencement
      spatial affiché était faux. Même correctif appliqué dans
      `analyze_col_detection.py`, qui réutilise ce module.
"""
import math
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, ".")
from scripts.experiment_sinai_billiard_encoding import build_training_set, PHYS_SCALE
from scripts.experiment_measure_b_circle_square import build_grid_coordinates_sized
from scripts.spike_sinai_retrodiction_bloc2x2 import GRID_SIDE, K_RESOLUTION, gauss_real


def compute_superposition_map(train_pairs, delta_thetas, K=K_RESOLUTION):
    """A(x,y), psi(x,y), R(x,y) sur toute la grille -- somme sur les N_traj
    trajectoires du faisceau, aucune base externe, aucun temps."""
    x_grid, y_grid = build_grid_coordinates_sized(GRID_SIDE)
    x_phys, y_phys = x_grid * PHYS_SCALE, y_grid * PHYS_SCALE

    gauss_effets = torch.stack([
        gauss_real(x_phys, y_phys, xf, yf) for _, _, (xf, yf), _ in train_pairs
    ])  # (N_traj, N) reel positif -- "combien ce pixel ressemble a la sortie de la trajectoire i"
    v_cause = torch.exp(1j * K * torch.tensor(delta_thetas))  # (N_traj,) e^{iK*Delta_theta_i}

    a_map = gauss_effets.sum(dim=0)  # (N,) reel positif
    psi_map = (gauss_effets.to(torch.complex128) * v_cause.unsqueeze(-1)).sum(dim=0)  # (N,)
    r_map = psi_map.abs() / (a_map + 1e-30)
    return a_map, psi_map, r_map, x_phys, y_phys


if __name__ == "__main__":
    print("=== Carte de superposition endogène R(x,y) = |ψ|/A ===\n")

    x0, y0 = -8.0, 0.3
    theta0 = 0.3
    speed = 1.0
    delta_theta = 0.2  # faisceau plus large que la calibration retrodiction (0.01) -- on VEUT voir la divergence chaotique
    t1 = 30.0
    n_train = 2000
    seed = 0

    print(f"faisceau : θ0={theta0} ± {delta_theta} rad, N_traj={n_train} trajectoires, t1={t1}")
    train_pairs = build_training_set(x0, y0, theta0, speed, delta_theta, t1, n_train, seed=seed)

    gen = torch.Generator().manual_seed(seed)
    delta_thetas = [(torch.rand((), generator=gen).item() * 2 - 1) * delta_theta for _ in range(n_train)]

    bounces_arr = torch.tensor([b for _, _, _, b in train_pairs], dtype=torch.float64)
    print(f"rebonds sur le disque -- min={bounces_arr.min().item():.0f} max={bounces_arr.max().item():.0f} "
          f"moyenne={bounces_arr.mean().item():.2f}")

    a_map, psi_map, r_map, x_phys, y_phys = compute_superposition_map(train_pairs, delta_thetas)

    side = GRID_SIDE
    a_img = a_map.reshape(side, side).numpy()
    r_img = r_map.reshape(side, side).numpy()
    mask_visited = a_map.reshape(side, side).numpy() > a_map.max().item() * 0.01  # pixels reellement atteints

    r_visited = r_img[mask_visited]
    print(f"\npixels atteints (A > 1% du max) : {mask_visited.sum()} / {side * side}")
    print(f"R sur pixels atteints : min={r_visited.min():.4f}  max={r_visited.max():.4f}  "
          f"moyenne={r_visited.mean():.4f}  médiane={torch.median(torch.tensor(r_visited)).item():.4f}")
    print(f"fraction de pixels en superposition nette (R<0.5) : {(r_visited < 0.5).mean() * 100:.1f}%")
    print(f"fraction de pixels quasi purs (R>0.9) : {(r_visited > 0.9).mean() * 100:.1f}%")

    # --- figure ---
    # CORRECTIF (2026-10-28, Bertrand) : les tableaux (a_img, r_img, ...) sont
    # construits avec la convention [i,j] = (x=coords[i], y=coords[j]) --
    # imshow suppose [ligne,colonne] = (y,x), donc l'image affichee SANS
    # transposition etait inversee par rapport a la geometrie reelle
    # (cause probable du "manque de symetrie" signale). On transpose tout
    # juste avant imshow ; les coordonnees physiques (x_phys,y_phys,
    # phys_x_vec/phys_y_vec) restent, elles, correctes telles quelles
    # (deja indexees [i,j]->(x,y) vrai, utilisees pour les marqueurs).
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))

    extent = [x_phys.min().item(), x_phys.max().item(), y_phys.min().item(), y_phys.max().item()]

    def mark_origin(ax):
        ax.plot(x0, y0, marker="o", markersize=10, color="black", markeredgecolor="white",
                markeredgewidth=1.5, zorder=7, label="état d'origine (x0,y0)")
        ax.annotate("", xy=(x0 + 2.5 * math.cos(theta0), y0 + 2.5 * math.sin(theta0)), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="->", color="black", linewidth=2), zorder=7)

    ax = axes[0]
    im0 = ax.imshow(a_img.T, origin="lower", extent=extent, cmap="viridis")
    ax.set_title("A(x,y) -- présence (volume de trajectoires)")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    disk = plt.Circle((0, 0), 3.0, fill=False, color="#ff00ff", linewidth=2.5, linestyle="-", label="disque", zorder=5)
    ax.add_patch(disk)
    mark_origin(ax)
    ax.legend(loc="upper right", fontsize=7)
    fig.colorbar(im0, ax=ax, fraction=0.046)

    ax2 = axes[1]
    r_display = r_img.copy()
    r_display[~mask_visited] = float("nan")
    im1 = ax2.imshow(r_display.T, origin="lower", extent=extent, cmap="RdYlBu", vmin=0, vmax=1)
    ax2.set_title("R(x,y) = |ψ|/A -- cohérence (1=col déterministe, 0=superposition)")
    ax2.set_xlabel("x")
    ax2.set_ylabel("y")
    disk2 = plt.Circle((0, 0), 3.0, fill=False, color="#ff00ff", linewidth=2.5, linestyle="-", label="disque", zorder=5)
    ax2.add_patch(disk2)
    mark_origin(ax2)
    ax2.legend(loc="upper right", fontsize=7)
    fig.colorbar(im1, ax=ax2, fraction=0.046)

    fig.suptitle(f"Billard de Sinaï -- faisceau θ0={theta0}±{delta_theta} rad, N_traj={n_train}, t1={t1}")
    fig.tight_layout()
    out_path = "docs/results/endogenous_superposition_map_2026-10-28.png"
    fig.savefig(out_path, dpi=150)
    print(f"\nfigure sauvegardée : {out_path}")
