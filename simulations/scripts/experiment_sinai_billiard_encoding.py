"""Billard de Sinaï -- encodage en paquets d'onde cohérents et
construction de la mémoire hétéro-associative `W` (2026-10-23).

Suite de `experiment_sinai_billiard_physics.py` (chaos confirmé :
divergence `0,027→1,25→20,8` entre 2 et 3 rebonds sur le disque pour
`dθ=10⁻⁵` ; répartition en 4 quadrants à `t1=100`, structure non
triviale, ni pic unique ni bruit uniforme).

Encodage (correction de Gémini, acceptée -- `contributions/gémini/Billard_Sinai`) :
chaque état physique `(x,y,vx,vy)` devient un paquet d'onde cohérent
(état de Glauber) sur la grille :
  ξ(x,y) = gaussienne(position, Δx) · exp(i·k_scale·(vx·x+vy·y))
Le module code la position (et son incertitude spatiale), la phase
code la direction/vitesse -- sans ça, la "cause" n'aurait aucune
information cinétique (amnésie cinétique signalée par Gémini).

Construction de `W` -- hétéro-associative, sur `N_traj` exemples (PAS un
seul couple comme `W_seq`) : `ξ_cause_i` est construit depuis la
condition initiale RÉELLEMENT tirée pour l'essai `i` (pas une cause
"canonique" répétée -- sinon `W` serait de rang 1 et ne pourrait
jamais encoder une distribution multi-modale) :
  W = (1/N_traj) Σ_i ξ_effet_i · ξ_cause_i†
Interroger `W` avec une cause-requête `ξ_query` donne
`W@ξ_query = (1/N_traj)Σ_i⟨ξ_cause_i|ξ_query⟩·ξ_effet_i` -- une moyenne des
effets pondérée par la ressemblance de chaque essai à la requête,
exactement le comportement attendu d'une mémoire associative à noyau.

PORTÉE : réutilise `simulate_sinai_trajectory` (déjà validé) et
  `build_grid_coordinates_sized` (déjà dans le projet) -- nouveauté :
  l'encodage en paquet d'onde et la construction multi-exemples de `W`.
"""
import math
import sys

import torch

sys.path.insert(0, ".")
from scripts.experiment_sinai_billiard_physics import simulate_sinai_trajectory
from scripts.experiment_measure_b_circle_square import build_grid_coordinates_sized

GRID_SIDE = 40
BOX_HALF_PHYS = 10.0
DISK_RADIUS_PHYS = 3.0
PHYS_SCALE = BOX_HALF_PHYS / ((GRID_SIDE - 1) / 2.0)  # grid -> physique


def build_coherent_state(x_phys, y_phys, vx, vy, grid_side=GRID_SIDE, sigma_x_phys=1.0,
                          k_scale=150.0):
    """k_scale=150 calibre (2026-10-23, verifie numeriquement avant ce
    choix -- k_scale=3 donnait des ξ_cause quasi identiques,
    |<xi(theta0)|xi(theta0+0.01)>|=0.9998, sur toute la plage de
    delta_theta utilisee a l'entrainement, rendant W quasi rang-1) :
    donne |<xi(theta0)|xi(theta0+delta_theta_max)>|~0.57 a l'extremite
    de la plage d'entrainement (delta_theta=0.01), une resolution
    angulaire raisonnable, pas degeneree."""
    x_vals_grid, y_vals_grid = build_grid_coordinates_sized(grid_side)
    x_vals_phys = x_vals_grid * PHYS_SCALE
    y_vals_phys = y_vals_grid * PHYS_SCALE
    gauss = torch.exp(-((x_vals_phys - x_phys) ** 2 + (y_vals_phys - y_phys) ** 2)
                       / (2 * sigma_x_phys ** 2))
    phase = torch.exp(1j * k_scale * (vx * x_vals_phys + vy * y_vals_phys))
    xi = (gauss.to(torch.complex128) * phase)
    return xi / xi.norm()


def build_training_set(x0, y0, theta0, speed, delta_theta, t1, n_samples, seed):
    gen = torch.Generator().manual_seed(seed)
    pairs = []
    for i in range(n_samples):
        dtheta = (torch.rand((), generator=gen).item() * 2 - 1) * delta_theta
        theta = theta0 + dtheta
        vx0, vy0 = speed * math.cos(theta), speed * math.sin(theta)
        _, xs, ys, bounces = simulate_sinai_trajectory(
            x0, y0, vx0, vy0, t1, BOX_HALF_PHYS, DISK_RADIUS_PHYS, dt=0.001, record_every=1000)
        xi_cause = build_coherent_state(x0, y0, vx0, vy0)
        xi_effet = build_coherent_state(xs[-1], ys[-1], 0.0, 0.0)  # vitesse finale ignoree ici
        pairs.append((xi_cause, xi_effet, (xs[-1], ys[-1]), bounces))
    return pairs


def build_hetero_associative_w(pairs):
    n = pairs[0][0].shape[0]
    w = torch.zeros((n, n), dtype=torch.complex128)
    for xi_cause, xi_effet, _, _ in pairs:
        w = w + torch.outer(xi_effet, xi_cause.conj())
    return w / len(pairs)


if __name__ == "__main__":
    x0, y0 = -8.0, 0.3
    theta0 = 0.3
    speed = 1.0
    delta_theta = 0.01
    t1 = 100.0
    n_train = 200
    n_test = 40

    print("=== Construction de W hetero-associatif -- billard de Sinai ===\n")
    print(f"Parametres : x0={x0},y0={y0},theta0={theta0},delta_theta={delta_theta},"
          f"t1={t1},n_train={n_train}\n")

    train_pairs = build_training_set(x0, y0, theta0, speed, delta_theta, t1, n_train, seed=0)
    bounces = [p[3] for p in train_pairs]
    print(f"Rebonds sur le disque (train) : moy={sum(bounces)/len(bounces):.2f} "
          f"min={min(bounces)} max={max(bounces)}")

    w = build_hetero_associative_w(train_pairs)
    print(f"||W||_F = {w.norm().item():.4f}  rang approx (valeurs singulieres>1e-6) = "
          f"{(torch.linalg.svdvals(w) > 1e-6).sum().item()}")

    # requete canonique = theta0 exact (sans perturbation)
    vx_q, vy_q = speed * math.cos(theta0), speed * math.sin(theta0)
    xi_query = build_coherent_state(x0, y0, vx_q, vy_q)
    xi_predicted = w @ xi_query
    xi_predicted = xi_predicted / xi_predicted.norm()

    print("\n=== Verite de terrain (nouveaux tirages, non vus a l'entrainement) ===")
    test_pairs = build_training_set(x0, y0, theta0, speed, delta_theta, t1, n_test, seed=12345)
    overlaps = []
    for _, xi_effet_test, (xf, yf), _ in test_pairs:
        ov = (xi_predicted.conj() @ xi_effet_test).abs().item() ** 2
        overlaps.append((ov, xf, yf))
    overlaps.sort(reverse=True)
    print("Recouvrement |<xi_predicted|xi_effet_test>|^2 pour les 10 tirages de test "
          "les plus proches de la prediction :")
    for ov, xf, yf in overlaps[:10]:
        print(f"  overlap={ov:.4f}  position_test=({xf:6.2f},{yf:6.2f})")
    print("... et les 5 plus eloignes :")
    for ov, xf, yf in overlaps[-5:]:
        print(f"  overlap={ov:.4f}  position_test=({xf:6.2f},{yf:6.2f})")

    torch.save({"w": w, "train_pairs_positions": [(p[2], p[3]) for p in train_pairs],
                "x0": x0, "y0": y0, "theta0": theta0, "t1": t1},
               "docs/results/sinai_billiard_w_2026-10-23.pt")
    print("\nSauvegarde : docs/results/sinai_billiard_w_2026-10-23.pt")
