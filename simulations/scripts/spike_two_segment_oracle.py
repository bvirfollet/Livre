"""Spike -- hermitian : oracle à deux segments via le pivot, étape 2
(2026-10-28), proposition de Gémini relayée par Bertrand -- fermeture du
point 3 du programme (Cause → Col → Cible).

Suite directe de l'étape 1 (`spike_spatiotemporal_pivot.py`, PIVOT
VALIDÉ à H=64, K=1, sur la trajectoire unique x0,y0=(-8,0.3), θ0=0.02,
t_max=12, un seul rebond à τ_col≈5,03).

Principe du test (précisé avant de coder) : la dynamique du billard est
EXACTEMENT RÉVERSIBLE (réflexions élastiques, aucune dissipation) --
inverser la vitesse et simuler EN AVANT avec le moteur physique réel
retrace EXACTEMENT le passé, à condition de partir d'un état exact. La
seule source d'erreur ici est donc la QUALITÉ DE LECTURE de M à l'instant
choisi (déjà quantifiée à l'étape 1 : bonne au pivot τ_col, pas garantie
ailleurs, cf. l'oscillation de lecture déjà diagnostiquée dans
`analyze_holographic_recall_superposition.py`). Ce spike teste si cette
erreur de lecture, une fois propagée en arrière à travers le rebond
(segment direct) vs AUTOUR du rebond en passant par le pivot (deux
segments, chacun localement lisse/non chaotique), s'amplifie
différemment.

Protocole :
  [Segment direct, 1 saut] Lire ξ(t_cible)=M·Ω(t_cible) -- état
    reconstruit à t_cible (pas l'état vrai). Inverser sa vitesse,
    simuler EN ARRIÈRE (moteur physique réel) sur toute la durée
    (t_cible-t0), à TRAVERS le rebond. Comparer l'état d'arrivée à
    l'état initial VRAI (x0,y0,θ0).
  [Oracle à deux segments, via le pivot] Lire ξ_col=M·Ω(τ_col) (état
    reconstruit au pivot, déjà validé précis à l'étape 1).
    - Segment amont : inverser sa vitesse, simuler EN ARRIÈRE sur
      (τ_col-t0) -- segment pré-rebond, lisse, non chaotique par
      construction (ligne droite). Comparer à l'état initial VRAI.
    - Segment aval : simuler EN AVANT sur (t_cible-τ_col) -- segment
      post-rebond, lisse. Comparer à l'état final VRAI (diagnostic,
      pas le critère principal).

Critère de succès (fixé a priori, cf. proposition de Gémini) : l'erreur
  spatiale du segment amont (deux segments) doit être nettement plus
  petite que l'erreur du segment direct (un saut), sur le MÊME horizon
  total (t0→t_cible), qui traverse le même rebond unique.

Réserve méthodologique explicite, actée avant de lancer le test : cette
trajectoire ne contient qu'UN SEUL rebond (t_max=12) -- la sensibilité
chaotique déjà quantifiée dans ce projet (divergence ×1,25 puis ×20,8
entre 2 et 3 rebonds) suggère qu'un seul rebond pourrait ne pas suffire
à produire une amplification chaotique dramatique. Un résultat modeste
ici serait cohérent avec cette donnée déjà établie, pas une invalidation
de l'idée -- à ne pas confondre.

PORTÉE : réutilise entièrement `build_spatiotemporal_pivot`
  (`spike_spatiotemporal_pivot.py`, déjà validé) et
  `simulate_sinai_trajectory` (déjà validé, utilisé ici EN AVANT et EN
  ARRIÈRE -- aucune modification du moteur physique).

RESULTAT (2026-10-28) : NON -- le critère de succès échoue sur cette
  trajectoire, avec un diagnostic clair (pas un échec inexpliqué).

  Chiffres (H=64, comme validé à l'étape 1) :
    erreur spatiale directe (1 saut, 1 rebond traversé)    : 0,372
    erreur spatiale deux segments, amont (1 rebond aussi!) : 2,690
    erreur angulaire directe   : 2,9°
    erreur angulaire amont     : 29,6°
  Le SAUT DIRECT fait MIEUX que l'oracle à deux segments -- l'inverse de
  l'attente. Deux causes diagnostiquées, pas supposées (balayage de H,
  règle des ≥3 tentatives, H=64/128/256/512/1024) :

  (a) Cette trajectoire n'a qu'UN SEUL rebond, et le segment post-rebond
      (τ_col→t_cible=12) est une LIGNE DROITE sans aucun autre événement.
      Lire M n'importe où le long de ce segment donne une direction
      fiable "gratuitement" (des milliers d'écritures redondantes et
      MUTUELLEMENT COHÉRENTES le long de la même droite se renforcent) --
      le saut direct bénéficie donc d'un avantage structurel propre à
      CETTE trajectoire (une ligne droite est triviale à inverser, sans
      aucune sensibilité), pas une preuve que franchir un rebond est
      facile en général.
  (b) La lecture au pivot lui-même reste imparfaite : la composante
      SPATIALE de ξ_col est IDENTIQUE quel que soit H (toujours le même
      pixel, à 0,213 pas de grille du vrai point de contact) -- seule la
      composante angulaire s'améliore avec H (53,4°→2,9° de H=8 à
      H=1024, cf. étape 1 et ce balayage). Mais le pixel reconstruit est
      SI PRÈS du bord courbe du disque que même une erreur angulaire de
      2,9° (H=1024) suffit à faire RE-PERCUTER le disque pendant le
      retour en arrière du segment amont (1 rebond parasite retrouvé à
      TOUS les H testés, sans exception) -- une SENSIBILITÉ GÉOMÉTRIQUE
      locale au rasant (le point de contact est une zone où la courbure
      du bord amplifie toute petite erreur de position/angle en un
      nouveau contact), pas un pur problème de résolution H.

  Erreur spatiale amont en fonction de H (tendance claire, mais jamais
  sous l'erreur directe) : H=64→2,690 ; 128→1,932 ; 256→1,389 ;
  512→1,043 ; 1024→0,815 -- décroît mais reste 2x pire que le direct
  (0,372) même à H=1024 (1024x le coût de H=1, portée déraisonnable).

DECISION : le test, TEL QUE CONSTRUIT sur cette trajectoire à un seul
  rebond, NE VALIDE PAS l'hypothèse de Gémini -- mais le diagnostic
  montre que ce n'est PAS une réfutation de l'idée centrale, c'est un
  défaut de CE CAS DE TEST : (1) une seule traversée de rebond ne
  représente pas l'accumulation chaotique réelle (déjà quantifiée ×1,25
  puis ×20,8 entre 2 et 3 rebonds ailleurs dans ce projet) -- il
  faudrait un t_cible après ≥2 rebonds pour que le saut direct affronte
  une vraie divergence chaotique ; (2) le segment post-rebond en ligne
  droite donne un avantage structurel non représentatif au saut direct.
  Prochaine étape, explicitement non faite ici (hors scope, nouvelle
  trajectoire à construire) : répéter ce protocole sur une trajectoire à
  ≥2 rebonds, avec t_cible placé APRÈS le second rebond -- le test
  pertinent que ce spike n'a pas encore pu faire passer.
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


def read_state(M, omega_vec, x_phys, y_phys):
    """Lit l'etat reconstruit (x,y,theta) a un instant donne (son vecteur
    de peigne omega_vec) depuis M -- pixel dominant du canal presence,
    phase du canal direction a ce pixel."""
    n_grid = GRID_SIDE * GRID_SIDE
    xi = (M @ omega_vec).reshape(n_grid, 2)
    presence = xi[:, 0].abs()
    idx_pixel = presence.argmax().item()
    x_rec, y_rec = x_phys[idx_pixel].item(), y_phys[idx_pixel].item()
    theta_rec = torch.angle(xi[idx_pixel, 1] / xi[idx_pixel, 0]).item() if \
        xi[idx_pixel, 0].abs() > 1e-12 else 0.0
    return x_rec, y_rec, theta_rec / K_DIRECTION  # K=1 ici, division explicite pour la generalite


def backward_simulate(x_start, y_start, theta_start, duration, record_every=10):
    """Simule EN ARRIERE : inverse la vitesse, simule le moteur physique
    reel EN AVANT -- par reversibilite exacte de la dynamique du billard,
    equivaut a remonter le temps depuis (x_start,y_start,theta_start)."""
    vx_rev, vy_rev = -SPEED * math.cos(theta_start), -SPEED * math.sin(theta_start)
    ts, xs, ys, bounces = simulate_sinai_trajectory(x_start, y_start, vx_rev, vy_rev, duration,
                                                      BOX_HALF, DISK_RADIUS, dt=DT_SIM, record_every=record_every)
    # direction d'arrivee (dans le sens de la simulation ARRIERE) -- l'etat "remonte" correspond
    # a une vitesse qui, remise a l'endroit (sens du temps reel), est l'opposee de celle-ci
    theta_arr = build_direction_signal(xs[-5:], ys[-5:], record_every * DT_SIM)[-1].item()
    theta_vrai_sens = math.atan2(math.sin(theta_arr + math.pi), math.cos(theta_arr + math.pi))
    return xs[-1], ys[-1], theta_vrai_sens, bounces


def forward_simulate(x_start, y_start, theta_start, duration, record_every=10):
    vx, vy = SPEED * math.cos(theta_start), SPEED * math.sin(theta_start)
    ts, xs, ys, bounces = simulate_sinai_trajectory(x_start, y_start, vx, vy, duration,
                                                      BOX_HALF, DISK_RADIUS, dt=DT_SIM, record_every=record_every)
    theta_arr = build_direction_signal(xs[-5:], ys[-5:], record_every * DT_SIM)[-1].item()
    return xs[-1], ys[-1], theta_arr, bounces


def angular_gap(a, b):
    return abs(math.atan2(math.sin(a - b), math.cos(a - b)))


if __name__ == "__main__":
    print("=== Spike -- oracle à deux segments via le pivot (étape 2) ===\n")

    omega0 = 2 * math.pi * SPEED / (2 * BOX_HALF)
    x0, y0, theta0 = -8.0, 0.3, 0.02
    vx0, vy0 = SPEED * math.cos(theta0), SPEED * math.sin(theta0)
    t_max = 12.0
    record_every = 10

    ts, xs, ys, bounces = simulate_sinai_trajectory(x0, y0, vx0, vy0, t_max, BOX_HALF, DISK_RADIUS,
                                                      dt=DT_SIM, record_every=record_every)
    print(f"trajectoire de référence : rebonds réels = {bounces}, n_échantillons = {len(ts)}")

    theta = build_direction_signal(xs, ys, record_every * DT_SIM)
    xs_t, ys_t = xs[:-1], ys[:-1]

    dtheta_dt = (theta[1:] - theta[:-1]).abs() / (record_every * DT_SIM)
    idx_bounce = dtheta_dt.argmax().item()
    t_bounce = ts[idx_bounce + 1]
    print(f"rebond réel à t={t_bounce:.4f}")

    t_cible = t_max
    x_cible_true, y_cible_true = xs[-1], ys[-1]
    theta_cible_true = theta[-1].item()
    print(f"cible : t_cible={t_cible}  état vrai=({x_cible_true:.4f},{y_cible_true:.4f},{theta_cible_true:.4f})")
    print(f"état initial vrai : (x0,y0,θ0)=({x0},{y0},{theta0})\n")

    print("--- Construction de M (H=64, K=1, réutilise build_spatiotemporal_pivot) ---")
    M, etas, taus, omega_matrix, x_phys, y_phys = build_spatiotemporal_pivot(
        xs_t, ys_t, theta, record_every * DT_SIM, omega0, power=2.0, h=64, eta_min=0.01)

    idx_col = etas[20:].argmax().item() + 20
    t_col = taus[idx_col].item()
    print(f"τ_col détecté à t={t_col:.4f} (écart au vrai rebond={abs(t_col - t_bounce):.4f}s)")

    print("\n--- [Segment direct, 1 saut] lecture à t_cible, retour en arrière à travers le rebond ---")
    x_cible_rec, y_cible_rec, theta_cible_rec = read_state(M, omega_matrix[-1], x_phys, y_phys)
    print(f"  état reconstruit à t_cible : ({x_cible_rec:.4f},{y_cible_rec:.4f},{theta_cible_rec:.4f})  "
          f"[vrai: ({x_cible_true:.4f},{y_cible_true:.4f},{theta_cible_true:.4f})]")
    x0_direct, y0_direct, theta0_direct, bounces_direct = backward_simulate(
        x_cible_rec, y_cible_rec, theta_cible_rec, t_cible)
    err_spatial_direct = math.hypot(x0_direct - x0, y0_direct - y0)
    err_angle_direct = angular_gap(theta0_direct, theta0)
    print(f"  retour à t=0 (direct) : ({x0_direct:.4f},{y0_direct:.4f},{theta0_direct:.4f})  "
          f"[{bounces_direct} rebond(s) traversé(s)]")
    print(f"  ERREUR SPATIALE (direct) : {err_spatial_direct:.4f}")
    print(f"  ERREUR ANGULAIRE (direct) : {err_angle_direct:.4f} rad ({math.degrees(err_angle_direct):.1f}°)")

    print("\n--- [Oracle à deux segments, via ξ_col] ---")
    x_col_rec, y_col_rec, theta_col_rec = read_state(M, omega_matrix[idx_col], x_phys, y_phys)
    print(f"  état reconstruit au pivot : ({x_col_rec:.4f},{y_col_rec:.4f},{theta_col_rec:.4f})")

    print("\n  [amont] pivot -> t0 (segment pré-rebond, lisse)")
    x0_amont, y0_amont, theta0_amont, bounces_amont = backward_simulate(
        x_col_rec, y_col_rec, theta_col_rec, t_col)
    err_spatial_amont = math.hypot(x0_amont - x0, y0_amont - y0)
    err_angle_amont = angular_gap(theta0_amont, theta0)
    print(f"  retour à t=0 (amont) : ({x0_amont:.4f},{y0_amont:.4f},{theta0_amont:.4f})  "
          f"[{bounces_amont} rebond(s) traversé(s)]")
    print(f"  ERREUR SPATIALE (amont) : {err_spatial_amont:.4f}")
    print(f"  ERREUR ANGULAIRE (amont) : {err_angle_amont:.4f} rad ({math.degrees(err_angle_amont):.1f}°)")

    print("\n  [aval] pivot -> t_cible (segment post-rebond, lisse, diagnostic)")
    x_cible_aval, y_cible_aval, theta_cible_aval, bounces_aval = forward_simulate(
        x_col_rec, y_col_rec, theta_col_rec, t_cible - t_col)
    err_spatial_aval = math.hypot(x_cible_aval - x_cible_true, y_cible_aval - y_cible_true)
    print(f"  arrivée à t_cible (aval) : ({x_cible_aval:.4f},{y_cible_aval:.4f},{theta_cible_aval:.4f})  "
          f"[{bounces_aval} rebond(s) traversé(s)]")
    print(f"  écart spatial (aval vs cible vraie) : {err_spatial_aval:.4f}")

    print("\n=== Résumé comparatif ===")
    print(f"Erreur spatiale  -- direct (1 saut, {bounces_direct} rebond traversé) : {err_spatial_direct:.4f}")
    print(f"Erreur spatiale  -- deux segments, amont ({bounces_amont} rebond)      : {err_spatial_amont:.4f}")
    gain = err_spatial_direct / max(err_spatial_amont, 1e-9)
    print(f"Gain (direct/amont) : ×{gain:.2f}")
    print(f"Erreur angulaire -- direct   : {math.degrees(err_angle_direct):.1f}°")
    print(f"Erreur angulaire -- amont    : {math.degrees(err_angle_amont):.1f}°")
    print(f"\nCritère de succès (amont nettement meilleur que direct) : "
          f"{'OUI' if err_spatial_amont < err_spatial_direct * 0.5 else 'NON'}")
