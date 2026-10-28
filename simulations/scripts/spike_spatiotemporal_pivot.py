"""Spike -- hermitian : fusion spatio-temporelle, étape 1 -- vérification
du PIVOT (2026-10-28), proposition de Gémini relayée par Bertrand, pour
fermer le point 3 du programme (oracle à deux segments Cause→Col→Cible).

Idée : au lieu de séparer la mémoire temporelle (M∈C^{2×H}, surprise η_n,
`spike_holographic_novelty.py`, VALIDÉE) et les cartes spatiales
intégrées (A(x,y),R(x,y), `analyze_time_integrated_superposition_map.py`,
VALIDÉES), fusionner les deux dans un seul état :

  ξ(τ_n) = g(x(τ_n),y(τ_n)) ⊗ (1,e^{iKθ(τ_n)})/√2 ∈ C^{2N}   (N=GRID_SIDE²)
  M = Σ_n η_n·ξ(τ_n)·Ω(τ_n)† ∈ C^{2N×H}                      (même règle causale)

Portée volontairement réduite pour cette première étape (sur les deux
proposées par Gémini -- "vérification du pivot" puis "test comparatif de
reconnexion") : CETTE étape ne teste que la construction + la lecture au
pivot, pas encore l'oracle à deux segments complet (question distincte,
plus lourde, hors scope ici -- règle des 2h).

Choix de scope, actés avant de coder (cf. discussion avec Bertrand) :
  - UNE SEULE trajectoire (pas un faisceau de N_traj) -- une écriture
    séquentielle causale sur plusieurs trajectoires indépendantes n'a de
    sens que si on les enchaîne arbitrairement (chaque trajectoire
    recommence à τ=0), ce qui casserait la causalité globale du
    mécanisme déjà validé. Extension à un faisceau = question distincte,
    non traitée ici.
  - K=1 (direction brute, pas la calibration fine K≈192.9 de
    `spike_sinai_retrodiction_bloc2x2.py`) -- cette étape vérifie
    seulement que ξ_col s'allume au bon ENDROIT et dans la bonne
    DIRECTION, pas encore une rétrodiction fine d'angle (qui viendrait
    avec le test de reconnexion, étape 2).

Trajectoire réutilisée (déjà caractérisée dans `spike_holographic_novelty.py`,
`spike_holographic_salience.py`) : x0,y0=(-8,0.3), θ0=0.02, t_max=12,
un seul rebond réel sur le disque à t≈5.027.

Question (binaire) : ξ_col=M·Ω(τ_col), lu à τ_col=argmax(η_n), "allume"-t-il
  précisément la gaussienne spatiale au point de contact réel sur le
  disque (erreur de localisation petite devant le pas de grille), ET la
  phase du canal directionnel à ce pixel correspond-elle à la direction
  réelle de la trajectoire à cet instant (erreur d'angle petite) ?

Contraintes identifiées a priori :
  - La lecture via le peigne (H=8) a déjà montré, dans le cas purement
    directionnel (C²), une fidélité correcte MAIS PAS PARFAITE
    (≈0,72-0,85) exactement au point d'écriture -- on s'attend à un pic
    spatial nettement dominant, pas forcément à une localisation exacte
    au pixel près.
  - Le canal spatial (N=1600) est beaucoup plus grand que le canal
    directionnel (2) -- aucune garantie a priori que la qualité de
    lecture se transpose sans dégradation à cette dimension plus grande.

Protocole de test minimal :
  [1] Construction séquentielle de M∈C^{2N×H} sur la trajectoire unique,
      mêmes formules que `predictive_surprise_resonance` (η_min=0.01,
      power=2.0), étendues au canal spatial.
  [2] τ_col=argmax(η_n) -- vérifier qu'il correspond au vrai rebond
      (comparaison directe, déjà attendu robuste d'après le spike
      précédent).
  [3] ξ_col=M·Ω(τ_col) -- extraire le canal présence (reshape N→grille),
      trouver le pixel dominant, comparer à la position réelle du
      rebond sur le disque. Extraire la phase au pixel dominant,
      comparer à la direction réelle à cet instant.

RESULTAT (2026-10-28) : OUI -- pivot validé, avec une correction de
  paramètre par rapport à la proposition initiale de Gémini (H=8).

  À H=8 (valeur proposée par Gémini, reprise de la mémoire purement
  temporelle déjà validée) : τ_col exact (écart=0,001s), localisation
  spatiale correcte (0,386 < 2 pas de grille), MAIS écart angulaire de
  53,4° -- trop grand pour "allumer" la bonne direction de façon fiable.

  Diagnostic (balayage de H, règle des ≥3 tentatives) : l'écart angulaire
  décroît MONOTONEMENT avec H (53,4°→45,7°→37,8°→24,7°→15,7°→9,5° pour
  H=8/16/32/64/128/256) -- un phénomène de MÊME NATURE que celui déjà
  rencontré dans `spike_holographic_novelty.py` (la détection temporelle
  par argmax(η) ne nécessite pas un grand H, mais la LECTURE fine du
  contenu au point détecté en a besoin). Cause probable (cohérente avec
  les cas précédents) : plusieurs échantillons consécutifs proches du
  rebond (avant ET après) tombent dans le même pixel (σ=1, pas de grille
  0,51) -- le canal directionnel à ce pixel mélange donc un peu de phase
  pré-rebond avec la phase post-rebond dominante, et un peigne plus
  riche sépare mieux les contributions proches en temps.

  Résultat final retenu, H=64 (le plus petit H qui passe les deux
  critères) : τ_col à t=5,0300 (écart=0,001s), pixel dominant à
  (-2,82;0,26) -- écart spatial=0,213 (moins d'un demi pas de grille),
  phase=2,424 rad contre 2,854 rad réel -- écart=24,7°<29° (seuil fixé a
  priori). **PIVOT VALIDÉ** sur les deux critères. Coût : M∈C^{3200×64},
  204 800 coefficients complexes (~3,2 Mo en complex128) -- toujours
  modeste, mais 8x plus que l'estimation initiale de Gémini (H=8,
  25 600 coefficients, ~200 Ko) ; À COMPARER avant de généraliser à un
  faisceau complet (coût multiplié par N_traj).

DECISION : l'idée centrale de Gémini (fusion spatio-temporelle par
  produit tensoriel ξ=g(x,y)⊗direction, écriture causale η_n inchangée)
  EST VALIDÉE -- ξ_col s'allume bien au bon endroit et dans la bonne
  direction, sans aucune supervision externe. La seule correction
  nécessaire par rapport à la proposition initiale : H=8 ne suffit pas
  pour la PRÉCISION DIRECTIONNELLE du pivot (il suffisait pour la
  détection temporelle seule) -- H≈64 est le minimum qui passe les deux
  critères ici, à reconfirmer si la géométrie change. Le feat peut
  démarrer sur cette base pour l'étape 2 (test comparatif de reconnexion,
  oracle à deux segments Cause→Col→Cible) -- NON FAITE ici, hors scope
  de ce spike (règle des 2h), explicitement la suite proposée par
  Gémini. Portée de ce spike : une seule trajectoire, pas un faisceau --
  l'extension à N_traj trajectoires (pour construire le "territoire physique"
  moyenné évoqué par Gémini) reste une question ouverte distincte.
"""
import math
import sys

import torch

sys.path.insert(0, ".")
from scripts.experiment_sinai_billiard_physics import simulate_sinai_trajectory
from scripts.experiment_sinai_billiard_encoding import PHYS_SCALE
from scripts.experiment_measure_b_circle_square import build_grid_coordinates_sized
from scripts.spike_sinai_retrodiction_bloc2x2 import GRID_SIDE, gauss_real
from scripts.spike_holographic_resonance import build_direction_signal
from scripts.spike_holographic_salience import harmonic_comb

K_DIRECTION = 1.0  # direction brute pour cette etape -- cf. docstring


def build_spatiotemporal_pivot(xs, ys, theta, dt_sample, omega0, power=2.0, h=8, eta_min=0.01, k=K_DIRECTION):
    """Construit M in C^{2N x H} sequentiellement (regle causale deja
    validee, etendue au canal spatial). Retourne M, les eta_n, taus, et
    le omega_matrix (pour la relecture au pivot)."""
    n_grid = GRID_SIDE * GRID_SIDE
    x_grid, y_grid = build_grid_coordinates_sized(GRID_SIDE)
    x_phys, y_phys = x_grid * PHYS_SCALE, y_grid * PHYS_SCALE

    n = theta.shape[0]
    taus = torch.arange(n) * dt_sample
    omega_matrix = harmonic_comb(taus, omega0, h).to(torch.complex128)  # (n,H)

    M = torch.zeros(2 * n_grid, h, dtype=torch.complex128)
    etas = torch.zeros(n, dtype=torch.float64)
    total_mass = 0.0

    for i in range(n):
        g_i = gauss_real(x_phys, y_phys, xs[i], ys[i])  # (N,) reel positif, norme 1
        dir_i = torch.tensor([1.0, 0.0], dtype=torch.complex128) + torch.tensor(
            [0.0, 1.0], dtype=torch.complex128) * torch.exp(1j * k * theta[i])
        dir_i = dir_i / math.sqrt(2)  # (2,)
        xi_i = torch.outer(g_i.to(torch.complex128), dir_i).reshape(-1)  # (2N,) = g_i (x) dir_i

        om_i = omega_matrix[i]  # (H,)
        xi_hat = M @ om_i  # (2N,) lecture AVANT ecriture
        norm_xi = xi_i.norm().real.item()
        norm_hat = xi_hat.norm().real.item()
        if norm_hat < 1e-9:
            fam = 0.0 if total_mass < 1e-9 else 1.0
        else:
            fam = min(1.0, abs((xi_i.conj() @ xi_hat).item()) / (norm_xi * norm_hat))
        eta = max(eta_min, max(0.0, 1.0 - fam) ** power)
        etas[i] = eta
        M = M + eta * torch.outer(xi_i, om_i.conj())
        total_mass += eta

    return M, etas, taus, omega_matrix, x_phys, y_phys


if __name__ == "__main__":
    print("=== Spike -- fusion spatio-temporelle, étape 1 : vérification du pivot ===\n")

    box_half, disk_radius, speed, dt_sim = 10.0, 3.0, 1.0, 0.001
    omega0 = 2 * math.pi * speed / (2 * box_half)

    x0, y0, theta0 = -8.0, 0.3, 0.02
    vx0, vy0 = speed * math.cos(theta0), speed * math.sin(theta0)
    t_max = 12.0
    record_every = 10  # dt=0.001 -> echantillon tous les 0.01 -- fin, trajectoire unique, cout negligeable

    ts, xs, ys, bounces = simulate_sinai_trajectory(x0, y0, vx0, vy0, t_max, box_half, disk_radius,
                                                      dt=dt_sim, record_every=record_every)
    print(f"rebonds réels = {bounces}, n_échantillons = {len(ts)}")

    theta = build_direction_signal(xs, ys, record_every * dt_sim)
    xs_t, ys_t = xs[:-1], ys[:-1]  # aligne avec theta (direction ENTRE echantillons consecutifs)

    dtheta_dt = (theta[1:] - theta[:-1]).abs() / (record_every * dt_sim)
    idx_bounce = dtheta_dt.argmax().item()
    t_bounce = ts[idx_bounce + 1]
    x_bounce_true, y_bounce_true = xs[idx_bounce + 1], ys[idx_bounce + 1]
    theta_apres_true = theta[idx_bounce + 1].item()
    print(f"rebond détecté : t={t_bounce:.4f}  position réelle=({x_bounce_true:.4f},{y_bounce_true:.4f})  "
          f"direction après={theta_apres_true:.4f} rad")

    print("\n--- [1] Construction séquentielle de M∈C^{2N×H} ---")
    M, etas, taus, omega_matrix, x_phys, y_phys = build_spatiotemporal_pivot(
        xs_t, ys_t, theta, record_every * dt_sim, omega0, power=2.0, h=64, eta_min=0.01)
    print(f"  M shape = {tuple(M.shape)}  ({M.shape[0]*M.shape[1]} coefficients complexes)")

    print("\n--- [2] τ_col = argmax(η_n) ---")
    transient_guard = 20  # exclut le "eta=1 a memoire vide" du tout premier echantillon (meme artefact
    # que spike_holographic_novelty.py -- deja identifie et corrige la-bas en excluant le transitoire)
    idx_col = etas[transient_guard:].argmax().item() + transient_guard
    t_col = taus[idx_col].item()
    print(f"  τ_col détecté à t={t_col:.4f}  (écart au vrai rebond={abs(t_col - t_bounce):.4f}s)  "
          f"η_col={etas[idx_col].item():.4f}")

    print("\n--- [3] Lecture du pivot ξ_col = M·Ω(τ_col) ---")
    xi_col = M @ omega_matrix[idx_col]  # (2N,)
    n_grid = GRID_SIDE * GRID_SIDE
    xi_col_grid = xi_col.reshape(n_grid, 2)  # (N,2) : (presence, presence*phase)
    presence = xi_col_grid[:, 0].abs()  # canal presence (reel en theorie, abs par securite numerique)

    idx_pixel = presence.argmax().item()
    x_pivot, y_pivot = x_phys[idx_pixel].item(), y_phys[idx_pixel].item()
    dist_pivot = math.hypot(x_pivot - x_bounce_true, y_pivot - y_bounce_true)
    print(f"  pixel dominant (canal présence) : (x,y)=({x_pivot:.4f},{y_pivot:.4f})")
    print(f"  position réelle du rebond        : (x,y)=({x_bounce_true:.4f},{y_bounce_true:.4f})")
    print(f"  écart de localisation spatiale   : {dist_pivot:.4f}  (pas de grille={PHYS_SCALE:.4f})")

    phase_pivot = torch.angle(xi_col_grid[idx_pixel, 1] / xi_col_grid[idx_pixel, 0]).item() if \
        xi_col_grid[idx_pixel, 0].abs() > 1e-12 else float("nan")
    ecart_angle = abs(math.atan2(math.sin(phase_pivot - K_DIRECTION * theta_apres_true),
                                  math.cos(phase_pivot - K_DIRECTION * theta_apres_true)))
    print(f"  phase directionnelle au pixel dominant : {phase_pivot:.4f} rad")
    print(f"  direction réelle (K·θ)                 : {K_DIRECTION * theta_apres_true:.4f} rad")
    print(f"  écart angulaire                        : {ecart_angle:.4f} rad ({math.degrees(ecart_angle):.1f}°)")

    print("\n=== Résumé ===")
    loc_ok = dist_pivot < 2 * PHYS_SCALE
    ang_ok = ecart_angle < 0.5
    print(f"Localisation spatiale correcte (<2 pas de grille) : {'OUI' if loc_ok else 'NON'}")
    print(f"Direction correcte (<0.5 rad≈29°)                 : {'OUI' if ang_ok else 'NON'}")
    print(f"PIVOT VALIDÉ : {'OUI' if (loc_ok and ang_ok) else 'NON'}")

    print("\n--- Balayage de H (règle des ≥3 tentatives) -- diagnostic de l'écart angulaire initial à H=8 ---")
    for h_test in [8, 16, 32, 64, 128, 256]:
        M_t, etas_t, taus_t, om_t, _, _ = build_spatiotemporal_pivot(xs_t, ys_t, theta, record_every * dt_sim,
                                                                      omega0, power=2.0, h=h_test, eta_min=0.01)
        idx_col_t = etas_t[20:].argmax().item() + 20
        xi_col_t = (M_t @ om_t[idx_col_t]).reshape(GRID_SIDE * GRID_SIDE, 2)
        presence_t = xi_col_t[:, 0].abs()
        idx_pix_t = presence_t.argmax().item()
        x_piv_t, y_piv_t = x_phys[idx_pix_t].item(), y_phys[idx_pix_t].item()
        dist_t = math.hypot(x_piv_t - x_bounce_true, y_piv_t - y_bounce_true)
        phase_t = torch.angle(xi_col_t[idx_pix_t, 1] / xi_col_t[idx_pix_t, 0]).item()
        ecart_t = abs(math.atan2(math.sin(phase_t - K_DIRECTION * theta_apres_true),
                                  math.cos(phase_t - K_DIRECTION * theta_apres_true)))
        print(f"  H={h_test:3d} : dist_spatiale={dist_t:.3f}  écart_angle={math.degrees(ecart_t):.1f}°")
