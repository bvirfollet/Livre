"""Spike -- hermitian : oracle bidirectionnel "contact d'éclair" -- la
rétrodiction reconnecte-t-elle réellement la cause à l'effet via la vraie
dynamique chaotique (billard de Sinai, 2026-10-27) ?

Branche explore/hermitian-lightning-oracle, cf. simulations/CLAUDE.md.
Suite du spike de rétrodiction bayésienne (validé : R_retro prédit
fiablement la qualité de θ̄_retro comme estimateur de Δθ) et de l'image de
Bertrand (traceurs d'éclair -- le "leader" descendant/avant et le
"streamer" montant/arrière ne se rejoignent que s'il y a contact exact ;
toute branche qui ne connecte pas s'effondre).

Ce spike teste une question DIFFÉRENTE du spike précédent, pas redondante :
le spike précédent montrait que θ̄_retro (lu directement depuis la mémoire
linéaire W†) est statistiquement proche du vrai θ. Celui-ci teste si, une
fois θ̄_retro RÉINJECTÉ dans la VRAIE dynamique chaotique (pas la mémoire
linéaire), elle reconnecte effectivement à l'effet-cible -- le chaos peut
amplifier une petite erreur de θ̄_retro en un grand écart de position
finale (sensibilité aux conditions initiales déjà établie dans ce projet),
donc la proximité de θ̄_retro ne garantit PAS a priori la reconnexion
physique réelle. C'est exactement le "contact" de l'éclair : un leader
proche qui ne touche pas exactement ne connecte pas.

Protocole :
  Pour chaque trajectoire de test (effet-cible = sa propre position
  finale, jamais vue par W) :
    1. θ̄_retro, R_retro via W† (mécanisme déjà validé).
    2. Simulation RÉELLE (physique complète) depuis θ̄_retro -> position
       atterrie prédite.
    3. Baseline : simulation réelle depuis un θ tiré uniformément dans la
       même plage d'entraînement -> position atterrie baseline.
    4. Erreur de reconnexion = distance(position atterrie, position
       cible), pour la rétrodiction ET pour la baseline.

Hypothèse (binaire) : l'erreur de reconnexion via θ̄_retro est-elle
significativement plus petite que la baseline aléatoire, ET cette
amélioration croît-elle avec R_retro (le contact est meilleur quand la
mémoire elle-même se dit confiante) ? Fausse si aucune des deux ne tient.

Protocole de test minimal :
  [1] 60 trajectoires de test fraîches (seed=2026), reconnexion via
      θ̄_retro vs baseline aléatoire -- comparaison PAIRÉE (même cible
      pour les deux), pas seulement une comparaison de moyennes.
  [2] Stratification par R_retro (médiane) -- l'avantage de la
      rétrodiction sur la baseline doit être plus net à R_retro élevé.
  [3] Garde-fou -- la baseline aléatoire doit avoir une erreur du même
      ordre que l'étalement spatial réel des positions d'atterrissage
      (sinon la comparaison serait triviale/dégénérée).

RESULTAT (2026-10-27) : PARTIEL -- dépend fortement de l'horizon
  temporel t1, 3 valeurs testées (règle des ≥3 tentatives).
  - t1=100 (valeur historique du projet, 2 rebonds) : gain quasi nul
    (0,029) et stratification INVERSÉE par rapport à l'hypothèse
    (R_retro élevé : gain=-0,37 ; R_retro bas : gain=+0,45) -- infirmé.
    Cause diagnostiquée : le chaos (sensibilité aux conditions
    initiales déjà établie dans ce projet, divergence 0,027->1,25->20,8
    entre 2 et 3 rebonds pour dtheta=1e-5) efface toute information
    utile de θ̄_retro avant t1=100 -- l'erreur de reconnexion (≈10,3)
    atteint l'échelle spatiale typique des cibles (≈8,9), signe d'une
    dynamique essentiellement aléatoire à cet horizon.
  - t1=3 (aucun rebond à cette config, vérifié) : résultat DÉGÉNÉRÉ --
    rétrodiction et baseline quasi identiques (écart=0,0001) car la
    particule n'a pas encore atteint le disque, Δθ=0,01 ne change quasi
    rien à la position atteinte en vol libre pur.
  - t1=10 (1 rebond, horizon intermédiaire, choisi après mesure directe
    du nombre de rebonds réels pour cette config -- pas une valeur
    arbitraire) : test PAIRÉ (même cible pour retro et baseline, plus
    rigoureux qu'une comparaison de moyennes) -- taux de victoire
    42/60=70% (rétrodiction meilleure que le hasard), t-statistique
    appairé=4,14 (significatif). Stratification par R_retro : taux de
    victoire 74,2% (R_retro élevé, n=31) contre 65,5% (R_retro bas,
    n=29) -- dans le bon sens, mais écart modeste, pas une démonstration
    écrasante.

DECISION : le "contact d'éclair" fonctionne, mais SEULEMENT dans la
  fenêtre de prévisibilité du système chaotique (ici, en-deçà du nombre
  de rebonds où la divergence exponentielle a eu le temps d'amplifier
  l'erreur résiduelle de θ̄_retro au-delà de l'échelle du paysage
  accessible). Au-delà de cet horizon, aucune quantité de précision
  bayésienne sur la cause ne peut compenser le chaos -- contrainte
  structurelle, pas un défaut d'implémentation. Implication directe
  pour le programme en 5 points : un "oracle à 2 segments" n'a de sens
  opérationnel que si les deux segments (cause->effet, effet->cause)
  restent chacun dans l'horizon de prévisibilité de la dynamique réelle
  -- à poser explicitement comme contrainte de conception pour toute
  suite (topologies de contraintes, structure de mémoire sparse).
"""
import math
import sys

import torch

sys.path.insert(0, ".")
from scripts.experiment_sinai_billiard_encoding import build_training_set, PHYS_SCALE
from scripts.experiment_sinai_billiard_physics import simulate_sinai_trajectory
from scripts.experiment_measure_b_circle_square import build_grid_coordinates_sized
from scripts.spike_sinai_retrodiction_bloc2x2 import gauss_real, K_RESOLUTION, GRID_SIDE


def compute_retrodiction(gauss_effets_train, v_cause_train, x_phys, y_phys, xf_goal, yf_goal, K):
    gauss_goal = gauss_real(x_phys, y_phys, xf_goal, yf_goal)
    w = gauss_effets_train @ gauss_goal
    z0 = w.sum() / math.sqrt(2)
    z1 = (w.to(torch.complex128) * v_cause_train).sum() / math.sqrt(2)
    theta_retro = torch.angle(z1).item()
    r_retro = (z1.abs() / z0.abs()).item() if z0.abs() > 0 else float("nan")
    return theta_retro / K, r_retro


if __name__ == "__main__":
    print("=== Spike -- oracle bidirectionnel (contact d'éclair) ===\n")

    x0, y0 = -8.0, 0.3
    theta0 = 0.3
    speed = 1.0
    delta_theta = 0.01
    t1 = 10.0  # horizon intermediaire (1 rebond, mesure directe) -- cf. RESULTAT, t1=100 echoue (chaos)
    n_train = 200
    n_test = 60
    seed_train, seed_test = 0, 2026

    print(f"--- Construction de la mémoire (n_train={n_train}) ---")
    train_pairs = build_training_set(x0, y0, theta0, speed, delta_theta, t1, n_train, seed=seed_train)
    test_pairs = build_training_set(x0, y0, theta0, speed, delta_theta, t1, n_test, seed=seed_test)

    gen_train = torch.Generator().manual_seed(seed_train)
    delta_thetas_train = [(torch.rand((), generator=gen_train).item() * 2 - 1) * delta_theta for _ in range(n_train)]
    gen_test = torch.Generator().manual_seed(seed_test)
    delta_thetas_test = [(torch.rand((), generator=gen_test).item() * 2 - 1) * delta_theta for _ in range(n_test)]
    gen_baseline = torch.Generator().manual_seed(13579)  # namespace disjoint

    x_grid, y_grid = build_grid_coordinates_sized(GRID_SIDE)
    x_phys, y_phys = x_grid * PHYS_SCALE, y_grid * PHYS_SCALE
    gauss_effets_train = torch.stack([gauss_real(x_phys, y_phys, xf, yf) for _, _, (xf, yf), _ in train_pairs])
    v_cause_train = torch.exp(1j * K_RESOLUTION * torch.tensor(delta_thetas_train))

    print(f"--- [1]+[2] Reconnexion sur {n_test} trajectoires de test fraîches (seed={seed_test}) ---\n")
    errs_retro, errs_baseline, r_retro_all, dist_to_goal_scale = [], [], [], []

    for i, (dtheta_test, (_, _, (xf_goal, yf_goal), _)) in enumerate(zip(delta_thetas_test, test_pairs)):
        dtheta_retro, r_retro = compute_retrodiction(
            gauss_effets_train, v_cause_train, x_phys, y_phys, xf_goal, yf_goal, K_RESOLUTION)

        theta_retro_abs = theta0 + dtheta_retro
        vx_r, vy_r = speed * math.cos(theta_retro_abs), speed * math.sin(theta_retro_abs)
        _, xs_r, ys_r, _ = simulate_sinai_trajectory(x0, y0, vx_r, vy_r, t1, 10.0, 3.0, dt=0.001, record_every=1)
        err_retro = math.hypot(xs_r[-1] - xf_goal, ys_r[-1] - yf_goal)

        dtheta_rand = (torch.rand((), generator=gen_baseline).item() * 2 - 1) * delta_theta
        theta_rand_abs = theta0 + dtheta_rand
        vx_b, vy_b = speed * math.cos(theta_rand_abs), speed * math.sin(theta_rand_abs)
        _, xs_b, ys_b, _ = simulate_sinai_trajectory(x0, y0, vx_b, vy_b, t1, 10.0, 3.0, dt=0.001, record_every=1)
        err_baseline = math.hypot(xs_b[-1] - xf_goal, ys_b[-1] - yf_goal)

        errs_retro.append(err_retro)
        errs_baseline.append(err_baseline)
        r_retro_all.append(r_retro)
        dist_to_goal_scale.append(math.hypot(xf_goal, yf_goal))

        if (i + 1) % 10 == 0:
            print(f"  ... {i + 1}/{n_test} trajectoires traitées")

    errs_retro = torch.tensor(errs_retro)
    errs_baseline = torch.tensor(errs_baseline)
    r_retro_all = torch.tensor(r_retro_all)

    print(f"\nErreur de reconnexion (rétrodiction)  : moyenne={errs_retro.mean().item():.4f}  "
          f"médiane={errs_retro.median().item():.4f}")
    print(f"Erreur de reconnexion (baseline alea.) : moyenne={errs_baseline.mean().item():.4f}  "
          f"médiane={errs_baseline.median().item():.4f}")
    print(f"[Garde-fou 3] échelle spatiale typique (|position cible|) : "
          f"moyenne={sum(dist_to_goal_scale) / len(dist_to_goal_scale):.4f}")

    print(f"\n--- [2] Stratification par R_retro (médiane) ---")
    median_r = r_retro_all.median().item()
    mask_high = r_retro_all >= median_r
    mask_low = r_retro_all < median_r
    print(f"  R_retro élevé (n={mask_high.sum().item()}) : "
          f"retro={errs_retro[mask_high].mean().item():.4f}  baseline={errs_baseline[mask_high].mean().item():.4f}  "
          f"gain={(errs_baseline[mask_high].mean() - errs_retro[mask_high].mean()).item():.4f}")
    print(f"  R_retro bas    (n={mask_low.sum().item()}) : "
          f"retro={errs_retro[mask_low].mean().item():.4f}  baseline={errs_baseline[mask_low].mean().item():.4f}  "
          f"gain={(errs_baseline[mask_low].mean() - errs_retro[mask_low].mean()).item():.4f}")

    diff = errs_baseline - errs_retro
    wins_mask = errs_retro < errs_baseline
    wins = wins_mask.sum().item()
    t_stat = diff.mean().item() / (diff.std().item() / math.sqrt(n_test))
    win_rate_high = wins_mask[mask_high].float().mean().item()
    win_rate_low = wins_mask[mask_low].float().mean().item()

    print(f"\n=== Résumé (test PAIRÉ -- même cible pour retro et baseline) ===")
    print(f"Taux de victoire (retro < baseline) : {wins}/{n_test} = {wins / n_test * 100:.1f}%")
    print(f"Différence moyenne appariée : {diff.mean().item():.4f}  t-statistique={t_stat:.3f}")
    print(f"Taux de victoire (R_retro élevé) : {win_rate_high * 100:.1f}%")
    print(f"Taux de victoire (R_retro bas)   : {win_rate_low * 100:.1f}%")
    print(f"Hypothèse validée (victoire>50% significative ET plus forte à R_retro élevé) : "
          f"{'OUI, partiellement' if (t_stat > 2.0 and win_rate_high > win_rate_low) else 'NON'}")
