"""Spike -- hermitian : oracle à deux segments, étape 2bis (2026-10-29) --
correctif de Gémini (dégagement balistique de frontière) + VRAI terrain de
test à ≥2 rebonds, suite directe de `spike_two_segment_oracle.py` (RESULTAT :
NON, deux causes diagnostiquées, piste non encore testée).

Gémini a relu ce diagnostic et proposé un correctif physique précis, pas
une nouvelle idée -- le pivot ξ_col est reconstruit À la surface du disque
(r≈R) ; réinjecter -v directement depuis ce point frontière fait détecter
une collision par le moteur physique dès le premier incrément `dt` si le
vecteur pointe d'un cheveu vers l'intérieur (cf. `simulate_sinai_trajectory`,
`experiment_sinai_billiard_physics.py` : la condition `r_new < disk_radius`
se déclenche au tout premier pas si le point de départ est déjà à r≈R et
que la vitesse a la moindre composante entrante). Correctif : décaler le
point de départ le long de la vitesse rétrograde de `2*dt` avant de lancer
la simulation (DÉGAGEMENT_BALISTIQUE), pour sortir franchement de la zone
d'exclusion avant d'entamer le vol libre. Appliqué ici aux DEUX fonctions
(`backward_simulate`, `forward_simulate`) -- erreur de temps induite
négligeable (2*dt=0,002s sur une durée totale de 5 à 35s, <0,05%).

Second changement, explicitement demandé par Gémini : remplacer la
trajectoire à un seul rebond (le défaut diagnostiqué en étape 2 -- un
segment post-rebond en ligne droite donnait un avantage structurel
déloyal au saut direct) par une trajectoire à VRAIS 2 rebonds sur le
disque, avec t_cible placé après le second. Recherchée par balayage de
theta0 (x0,y0=-8,0.3 inchangés, cf. étape 1/2) : theta0=0.15 donne
exactement 2 rebonds sur [0,40] (rebond 1 à t≈5,26 ; rebond 2 à t≈28,19).
t_cible=35.0 retenu (marge post-second-rebond ≈6,8s, comparable à la
marge post-rebond-unique de l'étape 2).

Protocole, critère de succès, et portée : INCHANGÉS par rapport à
`spike_two_segment_oracle.py` -- seul le pivot (celui de surprise
maximale, détecté par argmax(η) comme en étape 1/2, qui pourrait
correspondre à l'un OU l'autre rebond, pas décidé a priori) segmente le
problème en un amont (t0→pivot) et un aval (pivot→t_cible), chacun
traversant 0 ou 1 des deux rebonds selon où tombe le pivot -- PAS deux
segments forcés à un rebond chacun. Le saut direct, lui, traverse
nécessairement les DEUX rebonds sur tout [t0,t_cible].

RESULTAT (2026-10-29) : 1/8 -- critère franchi une seule fois sur 8
  combinaisons (H∈{64,128,256,512} × rebond∈{1er,2e}), pas de validation
  nette, mais un diagnostic structurel clair, pas un échec inexpliqué.

  Chiffres (H=64/128/256/512, err_direct quasi constante ~7,5-8,5 car
  indépendante du choix de rebond -- un seul segment direct par H) :

    rebond   H=64   H=128  H=256  H=512
    1er      1,26   1,10   1,09   2,10  (OUI à H=512 seulement)
    2e       0,45   0,53   1,20   0,44

  Trois correctifs de Gémini appliqués avant ce run (tous corrects,
  aucun n'est resté ouvert) :
  (1) angle incident/réfléchi distingués : lecture à l'index juste AVANT
      le rebond (`idx_pre`) pour l'amont, au lieu d'un seul pivot partagé
      ambigu au point exact de la discontinuité -- le signal de direction
      par différence finie enjambe le rebond et y est corrompu.
  (2) dégagement radial (`degager_de_la_frontiere`) remplaçant le
      dégagement temporel `2dt` de l'étape 2 (v1) -- `2dt=0,002` phys était
      en effet négligeable face au pas de grille (`PHYS_SCALE≈0,513`),
      comme signalé ; projection radiale à `DISK_RADIUS+0,6` avant de
      lancer la simulation, indépendante de `dt`.
  (3) fermeture bicausale déjà correcte, vérifiée ne pas être un défaut :
      le segment amont EST une rétrodiction (simulation arrière depuis le
      pivot), pas une propagation directe déguisée -- seul le segment
      aval (diagnostic, hors critère de décision) est une propagation
      avant.

  DEUX causes structurelles trouvées, cette fois (balayage H × rebond
  complet, pas une hypothèse non testée) :
  (a) **Le choix du rebond pivot domine le résultat, plus que H.** Pivot
      sur le 1er rebond (le plus PRÈS de t0) : l'amont devient un segment
      court et presque toujours sans rebond propre (`bounces_amont=0` à
      H=64/128/256) -- gain croissant avec H, franchit le seuil à H=512
      (2,10). Pivot sur le 2e rebond (près de t_cible) : l'amont doit
      alors retraverser TOUT le début de la trajectoire -- incluant le
      1er rebond -- un segment presque aussi long et chaotique que le
      trajet direct complet ; gain toujours <1,2, jamais de bénéfice.
      Le mécanisme d'argmax(η) de l'étape 1/2 (qui choisit le point de
      surprise maximale, sans notion de "lequel aide le plus la
      segmentation") n'a aucune raison de tomber sur le BON rebond --
      une vraie faiblesse de méthode à corriger avant toute généralisation.
  (b) **Persistance d'un rebond parasite au retour, même avec les
      correctifs.** `bounces_amont` reste ≥1 dans 5/8 cas malgré le
      dégagement radial à 0,6 (>pas de grille) -- l'erreur de lecture au
      pivot (jamais nulle) continue, dans ces cas, à placer le point
      dégagé sur une trajectoire qui recroise le disque un peu plus loin
      dans son parcours vers le passé (pas juste au premier pas comme en
      étape 2/v1) -- un dégagement ponctuel au départ ne protège pas
      toute la suite du trajet rétrograde.

DECISION : le critère pré-enregistré (gain≥2x) n'est PAS globalement
  validé (1/8), mais contrairement à l'étape 2 (v1), ce n'est plus "le
  saut direct gagne toujours" -- c'est "le gain dépend fortement, et de
  façon compréhensible, du choix du pivot". Hypothèse de Gémini ni
  confirmée ni infirmée par ce spike -- RECENTRÉE : la vraie variable
  cachée du protocole n'est pas seulement H ou le dégagement de
  frontière, c'est QUEL événement choisir comme pivot. Piste actionnable,
  explicitement non faite ici (hors scope, nouvelle règle de sélection à
  concevoir) : un critère de choix de pivot fondé sur la PORTÉE de la
  segmentation (préférer le rebond qui minimise la durée du plus long des
  deux segments résultants, pas celui de surprise maximale au sens de η)
  plutôt qu'un argmax(η) aveugle à cette considération géométrique.
"""
import math
import sys

import torch

sys.path.insert(0, ".")
from scripts.experiment_sinai_billiard_physics import simulate_sinai_trajectory
from scripts.experiment_sinai_billiard_encoding import PHYS_SCALE
from scripts.spike_sinai_retrodiction_bloc2x2 import GRID_SIDE
from scripts.spike_holographic_resonance import build_direction_signal
from scripts.spike_spatiotemporal_pivot import build_spatiotemporal_pivot, K_DIRECTION

BOX_HALF, DISK_RADIUS, SPEED, DT_SIM = 10.0, 3.0, 1.0, 0.001
# correctif Gemini (2026-10-29, second retour) : le dégagement temporel
# (2*dt=0,002 phys) est négligeable face au pas de grille (PHYS_SCALE≈0,513)
# -- l'erreur de reconstruction spatiale peut à elle seule placer le point
# lu À L'INTERIEUR du disque, bien au-delà de ce que 2 pas de temps corrigent.
# Remplacé par une PROJECTION RADIALE explicite, indépendante de dt : si le
# point lu est à r<DISK_RADIUS+MARGE, il est repoussé radialement à
# DISK_RADIUS+MARGE avant de lancer la simulation -- MARGE choisie
# délibérément > un pas de grille pour absorber l'erreur de reconstruction
# observée (cf. étape 1 : 0,213 pas de grille, mais ne pas supposer que ça
# reste aussi petit sur cette trajectoire plus longue/plus riche).
MARGE_DEGAGEMENT = 0.6  # phys units, > PHYS_SCALE (~0,513)


def read_state(M, omega_vec, x_phys, y_phys):
    n_grid = GRID_SIDE * GRID_SIDE
    xi = (M @ omega_vec).reshape(n_grid, 2)
    presence = xi[:, 0].abs()
    idx_pixel = presence.argmax().item()
    x_rec, y_rec = x_phys[idx_pixel].item(), y_phys[idx_pixel].item()
    theta_rec = torch.angle(xi[idx_pixel, 1] / xi[idx_pixel, 0]).item() if \
        xi[idx_pixel, 0].abs() > 1e-12 else 0.0
    return x_rec, y_rec, theta_rec / K_DIRECTION


def degager_de_la_frontiere(x, y):
    """Projection radiale hors de la zone d'exclusion du disque -- corrige
    le défaut signalé par Gémini (le dégagement temporel seul est trop
    faible face à l'erreur de reconstruction spatiale, elle-même de l'ordre
    du pas de grille)."""
    r = math.hypot(x, y)
    if r < DISK_RADIUS + MARGE_DEGAGEMENT:
        r_cible = DISK_RADIUS + MARGE_DEGAGEMENT
        if r < 1e-9:
            return r_cible, 0.0
        return x * r_cible / r, y * r_cible / r
    return x, y


def backward_simulate(x_start, y_start, theta_start, duration, record_every=10):
    """Simule EN ARRIERE -- dégagement radial (pas seulement temporel,
    correctif Gémini) avant d'entamer le vol libre."""
    x_deg, y_deg = degager_de_la_frontiere(x_start, y_start)
    vx_rev, vy_rev = -SPEED * math.cos(theta_start), -SPEED * math.sin(theta_start)
    ts, xs, ys, bounces = simulate_sinai_trajectory(x_deg, y_deg, vx_rev, vy_rev, duration,
                                                      BOX_HALF, DISK_RADIUS, dt=DT_SIM, record_every=record_every)
    theta_arr = build_direction_signal(xs[-5:], ys[-5:], record_every * DT_SIM)[-1].item()
    theta_vrai_sens = math.atan2(math.sin(theta_arr + math.pi), math.cos(theta_arr + math.pi))
    return xs[-1], ys[-1], theta_vrai_sens, bounces


def forward_simulate(x_start, y_start, theta_start, duration, record_every=10):
    """Idem, dégagement radial pour le segment aval."""
    x_deg, y_deg = degager_de_la_frontiere(x_start, y_start)
    vx, vy = SPEED * math.cos(theta_start), SPEED * math.sin(theta_start)
    ts, xs, ys, bounces = simulate_sinai_trajectory(x_deg, y_deg, vx, vy, duration,
                                                      BOX_HALF, DISK_RADIUS, dt=DT_SIM, record_every=record_every)
    theta_arr = build_direction_signal(xs[-5:], ys[-5:], record_every * DT_SIM)[-1].item()
    return xs[-1], ys[-1], theta_arr, bounces


def angular_gap(a, b):
    return abs(math.atan2(math.sin(a - b), math.cos(a - b)))


if __name__ == "__main__":
    print("=== Spike -- oracle à deux segments, étape 2bis (correctif + 2 rebonds réels) ===\n")

    omega0 = 2 * math.pi * SPEED / (2 * BOX_HALF)
    x0, y0, theta0 = -8.0, 0.3, 0.15
    vx0, vy0 = SPEED * math.cos(theta0), SPEED * math.sin(theta0)
    t_max = 35.0
    record_every = 10

    ts, xs, ys, bounces = simulate_sinai_trajectory(x0, y0, vx0, vy0, t_max, BOX_HALF, DISK_RADIUS,
                                                      dt=DT_SIM, record_every=record_every)
    print(f"trajectoire de référence : rebonds réels = {bounces}, n_échantillons = {len(ts)}")
    assert bounces == 2, f"attendu 2 rebonds reels, obtenu {bounces} -- trajectoire a reverifier"

    theta = build_direction_signal(xs, ys, record_every * DT_SIM)
    xs_t, ys_t = xs[:-1], ys[:-1]

    # detection des 2 rebonds reels sur le DISQUE -- par rayon r=sqrt(x^2+y^2)
    # proche de DISK_RADIUS (fiable, contrairement au pic de |dtheta/dt| qui
    # confond rebonds sur le disque et rebonds sur les murs -- piege rencontre
    # et corrige ici : le premier essai de ce script detectait un rebond MUR a
    # t=16.72 au lieu du vrai 2e rebond DISQUE a t=28.19)
    r_t = torch.tensor([math.hypot(x, y) for x, y in zip(xs, ys)])
    near_disk = (r_t < DISK_RADIUS * 1.02).nonzero().flatten().tolist()
    groups, cur = [], [near_disk[0]]
    for i in near_disk[1:]:
        if i - cur[-1] <= 5:
            cur.append(i)
        else:
            groups.append(cur)
            cur = [i]
    groups.append(cur)
    t_bounces_real = [ts[g[len(g) // 2]] for g in groups]
    assert len(t_bounces_real) == 2, f"attendu 2 contacts disque, trouve {len(t_bounces_real)}"
    print(f"rebonds DISQUE réels détectés à t={t_bounces_real[0]:.4f} et t={t_bounces_real[1]:.4f}")

    t_cible = t_max
    x_cible_true, y_cible_true = xs[-1], ys[-1]
    theta_cible_true = theta[-1].item()
    print(f"cible : t_cible={t_cible}  état vrai=({x_cible_true:.4f},{y_cible_true:.4f},{theta_cible_true:.4f})")
    print(f"état initial vrai : (x0,y0,θ0)=({x0},{y0},{theta0})\n")

    print("\n=== Balayage H x choix du pivot (1er ou 2e rebond disque), "
          "correctifs Gémini appliqués ===")
    print(f"{'H':>5} {'rebond':>7} {'t_col':>7} {'err_direct':>11} {'err_amont':>10} "
          f"{'bounces_amont':>14} {'gain':>6}  critère(≥2x)")
    resultats = []
    for H in [64, 128, 256, 512]:
        M, etas, taus, omega_matrix, x_phys, y_phys = build_spatiotemporal_pivot(
            xs_t, ys_t, theta, record_every * DT_SIM, omega0, power=2.0, h=H, eta_min=0.01)

        x_cible_rec, y_cible_rec, theta_cible_rec = read_state(M, omega_matrix[-1], x_phys, y_phys)
        x0_direct, y0_direct, theta0_direct, bounces_direct = backward_simulate(
            x_cible_rec, y_cible_rec, theta_cible_rec, t_cible)
        err_direct = math.hypot(x0_direct - x0, y0_direct - y0)

        for num_rebond, tb in enumerate(t_bounces_real, start=1):
            idx_col = (taus - tb).abs().argmin().item()
            # correctif Gemini (2026-10-29) : angle AVANT le rebond (incident,
            # distinct de l'angle apres reflexion) -- evite d'injecter le
            # meme angle ambigu dans les deux sens de propagation
            idx_pre = max(idx_col - 1, 0)
            t_col_pre = taus[idx_pre].item()
            x_pre, y_pre, theta_pre = read_state(M, omega_matrix[idx_pre], x_phys, y_phys)
            x0_amont, y0_amont, theta0_amont, bounces_amont = backward_simulate(
                x_pre, y_pre, theta_pre, t_col_pre)
            err_amont = math.hypot(x0_amont - x0, y0_amont - y0)
            gain = err_direct / max(err_amont, 1e-9)
            succes = gain >= 2.0
            resultats.append((H, num_rebond, gain, succes))
            print(f"{H:5d} {num_rebond:7d} {t_col_pre:7.3f} {err_direct:11.4f} {err_amont:10.4f} "
                  f"{bounces_amont:14d} {gain:6.2f}  {'OUI' if succes else 'NON'}")

    n_succes = sum(1 for _, _, _, s in resultats if s)
    print(f"\n{n_succes}/{len(resultats)} combinaisons (H, rebond) franchissent le critère "
          f"de succès (gain≥2x, amont ≤ moitié de l'erreur directe).")
