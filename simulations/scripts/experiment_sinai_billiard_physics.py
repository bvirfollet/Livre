"""Billard de Sinaï -- moteur physique et vérification du chaos
(2026-10-23, suite de la discussion Bertrand/Gémini, `contributions/gémini/Billard_Sinai`).

Objectif de cette première étape, AVANT tout encodage sur la grille
(discipline du projet -- vérifier les hypothèses physiques avant de
construire la machinerie de mesure) : confirmer que ce système est
réellement chaotique (divergence sensible aux conditions initiales
après rebond sur le disque central), et trouver un instant `t1`
raisonnable où la dispersion est déjà significative sans être devenue
triviale (balle sortie du billard par ex. -- impossible ici, murs
fermés, mais la dispersion pourrait couvrir toute la table).

Boîte carrée `[-L,L]×[-L,L]`, disque de rayon `R` centré à l'origine,
rebonds élastiques (réflexion spéculaire) sur les 4 murs ET sur le
disque.

PORTÉE : nouveau moteur physique (balle ponctuelle, rebonds
  élastiques) -- aucune primitive existante à réutiliser ici, c'est
  la première brique du test.
"""
import math

import torch


def simulate_sinai_trajectory(x0, y0, vx0, vy0, t_max, box_half=10.0, disk_radius=3.0,
                                dt=0.001, record_every=1):
    """Simule une trajectoire exacte dans le billard de Sinaï.
    Retourne (ts, xs, ys, vxs, vys) echantillonnes tous les
    `record_every` pas, et le nombre de rebonds sur le disque."""
    x, y, vx, vy = x0, y0, vx0, vy0
    t = 0.0
    n_steps = int(t_max / dt)
    ts, xs, ys = [], [], []
    disk_bounces = 0
    for step in range(n_steps):
        x_new = x + vx * dt
        y_new = y + vy * dt

        # mur gauche/droite
        if x_new > box_half:
            x_new = 2 * box_half - x_new
            vx = -vx
        elif x_new < -box_half:
            x_new = -2 * box_half - x_new
            vx = -vx
        # mur haut/bas
        if y_new > box_half:
            y_new = 2 * box_half - y_new
            vy = -vy
        elif y_new < -box_half:
            y_new = -2 * box_half - y_new
            vy = -vy

        # disque central -- reflexion speculaire si on le traverse
        r_new = math.sqrt(x_new ** 2 + y_new ** 2)
        if r_new < disk_radius:
            # normale au point de collision approx (sur le segment x->x_new)
            nx, ny = x_new / r_new, y_new / r_new
            v_dot_n = vx * nx + vy * ny
            vx = vx - 2 * v_dot_n * nx
            vy = vy - 2 * v_dot_n * ny
            # replace la balle juste a l'exterieur du disque
            x_new = nx * disk_radius
            y_new = ny * disk_radius
            disk_bounces += 1

        x, y = x_new, y_new
        t += dt
        if step % record_every == 0:
            ts.append(t)
            xs.append(x)
            ys.append(y)

    return ts, xs, ys, disk_bounces


if __name__ == "__main__":
    box_half = 10.0
    disk_radius = 3.0
    t_max = 15.0

    print("=== Verification du chaos -- billard de Sinai ===\n")

    # deux conditions initiales tres proches, visant le bord du disque
    x0, y0 = -8.0, 0.3
    theta0 = 0.02  # petit angle vers le disque
    speed = 1.0

    perturbations = [0.0, 1e-4, 1e-3, 1e-2]
    results = []
    for dtheta in perturbations:
        theta = theta0 + dtheta
        vx0 = speed * math.cos(theta)
        vy0 = speed * math.sin(theta)
        ts, xs, ys, bounces = simulate_sinai_trajectory(
            x0, y0, vx0, vy0, t_max, box_half, disk_radius, dt=0.001, record_every=100)
        results.append((dtheta, xs[-1], ys[-1], bounces))
        print(f"  dtheta={dtheta:.0e}  position finale=({xs[-1]:6.3f},{ys[-1]:6.3f})  "
              f"rebonds_disque={bounces}")

    print("\n--- Divergence par rapport a la trajectoire de reference (dtheta=0) ---")
    x_ref, y_ref = results[0][1], results[0][2]
    for dtheta, xf, yf, bounces in results[1:]:
        dist = math.sqrt((xf - x_ref) ** 2 + (yf - y_ref) ** 2)
        print(f"  dtheta={dtheta:.0e}  distance_finale_a_la_ref={dist:.4f}")
