"""Spike -- hermitian : résonance holographique corrigée (peigne harmonique
+ écriture hebbienne filtrée par saillance causale) sur le billard de Sinaï
(2026-10-28).

Branche explore/hermitian-holographic-salience, cf. simulations/CLAUDE.md.
Reprise de `spike_holographic_resonance.py` (INFIRMÉ le 2026-10-27), après
deux corrections de formalisation discutées avec Bertrand :

[Correction 1 -- peigne harmonique, pas incommensurable] Le spike précédent
  utilisait 8 fréquences MUTUELLEMENT INCOMMENSURABLES (multiples de
  √2,√3,√5,...). Aucune période commune n'existe entre elles : leurs phases
  ne peuvent jamais se réaligner nulle part, donc aucun phénomène de bord
  (Gibbs) n'était même mathématiquement accessible, quel que soit le réglage
  -- pas un défaut de calibration, un vice de construction. Corrigé : un seul
  fondamental ω₀ ancré PHYSIQUEMENT (ω₀=2π·speed/(2·box_half), la fréquence
  angulaire associée au temps de traversée de la boîte -- pas une valeur
  arbitraire), puis H VRAIES HARMONIQUES ω_h=h·ω₀ (h=1..H). Cohérent avec le
  principe (Bertrand, 2026-10-28) que l'esprit humain découvre les rapports
  de fréquence comme grille d'analyse -- mais seulement si rapports simples
  ENTRE harmoniques d'un même fondamental, pas des irrationnels isolés.

[Correction 2 -- écriture hebbienne filtrée par saillance causale] Le spike
  précédent intégrait W sur les 12000 échantillons SANS discernement --
  noyant la singularité du rebond sous des milliers de pas de vol libre
  quasi colinéaires (proposition Gémini, 2026-10-28). Corrigé : saillance
  causale S_n=tanh(β·‖Δv‖/dt) (vitesse constante par rebond élastique, donc
  ‖Δv_n‖=speed·√(2-2cos(Δθ_n)) calculable directement depuis le signal de
  direction déjà construit -- pas besoin d'un nouveau canal de vitesse).
  Seuil dur Θ : écriture dans W seulement si S_n≥Θ -- portail synaptique,
  pas une simple pondération continue (Gémini insiste sur l'élimination
  rigoureuse, pas l'atténuation).

Question (binaire, reprend celle de Spike A, avec les deux corrections) :
  la fidélité de reconstruction fid(τ)=Re⟨ξ(τ)|Z_fwd(τ)⟩/(‖ξ‖‖Z_fwd‖)
  présente-t-elle maintenant une signature localisée au rebond réel (pic de
  fidélité près du rebond, chute loin de lui) -- ET le nombre d'échantillons
  effectivement écrits dans W est-il réduit d'au moins ×100 par rapport aux
  ~12000 du spike précédent (condition explicite de Gémini) ?

Contraintes identifiées a priori :
  - En vol libre pur (pas de rebond), S_n≈0 partout -- W≈0 par construction,
    DÉGÉNÉRÉ (aucune écriture). Attendu, pas un bug : sert de témoin
    structurel (aucune fausse signature ne peut apparaître là où il n'y a
    rien à écrire), pas un cas à comparer "en fidélité" comme dans Spike A.
  - Un spike à bord unique (un seul rebond net) n'écrit qu'une poignée
    d'échantillons consécutifs autour de l'événement -- la réduction ×100
    est quasi automatique dès que Θ exclut le bruit numérique du vol libre ;
    le test réel porte sur la LOCALISATION de la fidélité, pas la
    compression (triviale ici).

Protocole de test minimal :
  [1] Saillance sur 1 trajectoire à 1 rebond (mêmes paramètres que Spike A :
      x0,y0=-8,0.3, θ0=0.02, speed=1, t_max=12, dt=0.001) -- vérifier
      S_n≈0 en vol libre, S_n→1 au rebond, compter n_actifs (Θ=0.5).
  [2] Construire W gaté + peigne harmonique, lire fid(τ)/R_fwd(τ) sur toute
      la trajectoire -- comparer la position du pic de fidélité au rebond
      réel (détecté indépendamment via |dθ/dt|, comme Spike A).
  [3] Comparaison qualitative : vol libre pur (témoin dégénéré, W≈0 --
      documenter, pas chercher une fidélité comparable), ET un second
      rebond à un autre instant pour vérifier que la localisation suit le
      rebond, pas un artefact de timing fixe.

RESULTAT (2026-10-28, corrigé le même jour après diagnostic plus poussé
  demandé par Bertrand) : OUI sur les deux critères, SANS troncature
  d'horizon -- le diagnostic initial ci-dessous (version précédente de ce
  commentaire) accusait à TORT le moteur physique `simulate_sinai_trajectory`
  d'une "avalanche de rebonds numériques fictifs" par frottement tangentiel
  sur le disque. **Ce diagnostic était faux**, corrigé après inspection
  directe des positions brutes autour de l'instant incriminé (t≈10,28) :
  la trajectoire y est en vol libre PUR, loin du disque (r≈8,24, disque à
  rayon 3) ET loin des murs -- aucun événement physique n'a lieu là.
  `simulate_sinai_trajectory` rapportait d'ailleurs correctement 1 seul
  rebond disque tout du long (`bounces=1`), jamais plus -- preuve directe
  que le moteur n'était jamais en cause.

  **Vraie cause, isolée par inspection directe de `theta(τ)`** :
  `build_direction_signal` (`spike_holographic_resonance.py`) castait les
  positions en `torch.tensor(xs)` SANS `dtype` -- donc en `float32` par
  défaut. Autour de `|x|≈8`, la précision absolue d'un `float32` (~1e-6)
  devient significative face aux déplacements par pas (~1e-3) : les
  différences `dx,dy` utilisées pour `atan2` héritent d'un bruit relatif de
  l'ordre de 0,1 à 1% -- suffisant pour faire osciller `theta` de ~1,6e-4
  rad à CHAQUE pas (vérifié : `theta` alterne entre deux valeurs fixes,
  2,853677... et 2,853833..., un pattern de quantification, pas un signal
  physique). Une fois divisé par `dt=0.001` dans la saillance
  (`‖Δv‖/dt`), ce bruit d'angle, pourtant minuscule en valeur absolue,
  suffisait à saturer `tanh(β·x)` et à franchir le seuil Θ=0,5 à presque
  chaque pas -- d'où les centaines de "clusters" observés, qui n'étaient
  qu'un artefact de précision numérique dans l'ESTIMATION du signal de
  direction, pas dans la dynamique simulée elle-même.

  **Correctif appliqué** : `build_direction_signal` caste maintenant
  explicitement en `dtype=torch.float64` (`spike_holographic_resonance.py`).
  Aucune modification de `simulate_sinai_trajectory` n'était nécessaire --
  le moteur physique n'avait pas de défaut à corriger, contrairement à ce
  que le commit précédent affirmait.

  [Résultat, sur l'horizon complet (t_max=12), SANS troncature, après
  correctif] :
  - Compression : ×5999,5 (2 échantillons actifs sur 11999, exactement les
    deux pas autour du seul vrai rebond) -- largement au-delà du ×100
    demandé par Gémini, et sans aucun échantillon parasite résiduel.
  - Localisation : pic de fidélité à 0,111 s du vrai rebond (trajectoire 1,
    fid=0,7257 au pic contre -0,249 en moyenne loin du rebond) et à
    0,001 s (trajectoire 2, quasi exact) -- les DEUX trajectoires
    indépendantes localisent correctement.
  - Témoin vol libre : dégénéré comme attendu (n_actifs=1/11999, W≈0 par
    construction) -- aucune fausse signature.

DECISION : les deux corrections de formalisation (peigne harmonique ancré
  physiquement + écriture hebbienne filtrée par saillance causale)
  RENVERSENT le verdict INFIRMÉ de Spike A -- la résonance holographique
  localise bien le rebond sans qu'aucun t1 ne soit fourni, sur les cas
  testés, SANS aucune restriction d'horizon. Le moteur physique
  (`simulate_sinai_trajectory`) n'a jamais eu de défaut -- erreur de
  diagnostic reconnue et corrigée le jour même, cause réelle isolée dans
  l'estimation du signal de direction (`float32` implicite), pas dans la
  dynamique simulée. Spike B (oracle bidirectionnel) n'est pas affecté,
  pour la même raison qu'avant (rétrodiction discrète bloc 2x2, pas ce
  mécanisme continu) -- mais sans qu'il y ait jamais eu de défaut du
  moteur physique à vérifier a posteriori.

QUESTION OUVERTE (Bertrand, 2026-10-28) -- traitée dans
  `spike_holographic_novelty.py` : la saillance causale (seuil dur sur
  ‖Δv‖) EXCLUT TOTALEMENT le vol libre de W (n_actifs=1-2 sur ~12000,
  tous au rebond) -- l'évolution en champ libre n'est donc plus du tout
  mémorisée, par construction, pas par accident. Est-ce souhaitable ? Et
  alternative proposée par Bertrand : moduler l'écriture par la
  NOUVEAUTÉ (nombre de figures similaires déjà apprises) plutôt que par
  la seule dynamique instantanée.
"""
import math
import sys

import torch

sys.path.insert(0, ".")
from scripts.experiment_sinai_billiard_physics import simulate_sinai_trajectory
from scripts.spike_holographic_resonance import build_direction_signal

H_HARMONICS = 8
BETA_SALIENCE = 50.0
THETA_SALIENCE = 0.5


def salience(theta, dt_sample, speed, beta=BETA_SALIENCE):
    """S_n = tanh(beta*||Δv_n||/dt), ||Δv_n||=speed*sqrt(2-2cos(Δθ_n))
    -- vitesse constante par rebond elastique, pas besoin d'un canal de
    vitesse explicite."""
    dtheta = theta[1:] - theta[:-1]
    dtheta = torch.atan2(torch.sin(dtheta), torch.cos(dtheta))  # wrap (-pi,pi]
    dv_norm = speed * torch.sqrt(torch.clamp(2 - 2 * torch.cos(dtheta), min=0.0))
    return torch.tanh(beta * dv_norm / dt_sample)  # (n-2,), aligné sur theta[1:-1]


def harmonic_comb(taus, omega0, h=H_HARMONICS):
    omegas = omega0 * torch.arange(1, h + 1, dtype=torch.float64)
    return torch.exp(1j * torch.outer(taus, omegas)) / math.sqrt(h)  # (n,H)


def gated_holographic_resonance(theta, dt_sample, speed, omega0, theta_salience=THETA_SALIENCE, h=H_HARMONICS):
    n = theta.shape[0]
    taus = torch.arange(n) * dt_sample
    xi = torch.stack([torch.ones(n), torch.exp(1j * theta)], dim=-1) / math.sqrt(2)  # (n,2)
    omega_matrix = harmonic_comb(taus, omega0, h)  # (n,H)

    s_n = salience(theta, dt_sample, speed)  # (n-1,), s_n[i] = saillance de la transition i->i+1
    s_tilde = torch.zeros(n, dtype=torch.float64)
    s_tilde[1:] = torch.where(s_n >= theta_salience, s_n, torch.zeros_like(s_n))
    n_actifs = (s_tilde > 0).sum().item()

    xi_c = xi.to(torch.complex128)
    om_c = omega_matrix.to(torch.complex128)
    W = (s_tilde.to(torch.complex128).unsqueeze(-1) * xi_c).T @ om_c.conj()  # (2,H)
    z_fwd = (W @ om_c.T).T  # (n,2)

    fid = (xi_c.conj() * z_fwd).sum(dim=-1).real / (xi_c.norm(dim=-1) * z_fwd.norm(dim=-1) + 1e-30)
    r_fwd = z_fwd[:, 1].abs() / (z_fwd[:, 0].abs() + 1e-30)
    return taus, fid, r_fwd, n_actifs, s_tilde


if __name__ == "__main__":
    print("=== Spike -- résonance holographique corrigée (harmoniques + saillance) ===\n")

    box_half, disk_radius, speed, dt_sim = 10.0, 3.0, 1.0, 0.001
    omega0 = 2 * math.pi * speed / (2 * box_half)
    print(f"ω₀ (fondamental, temps de traversée de la boîte) = {omega0:.6f} rad/s\n")

    print("--- [1]+[2] Trajectoire avec 1 rebond ---")
    x0, y0, theta0 = -8.0, 0.3, 0.02
    vx0, vy0 = speed * math.cos(theta0), speed * math.sin(theta0)
    t_max_1 = 12.0  # horizon complet -- plus de troncature necessaire, cf. correctif float64 (2026-10-28)
    ts, xs, ys, bounces = simulate_sinai_trajectory(x0, y0, vx0, vy0, t_max=t_max_1, box_half=box_half,
                                                      disk_radius=disk_radius, dt=dt_sim, record_every=1)
    print(f"  rebonds réels = {bounces}, n_échantillons = {len(ts)}")

    theta = build_direction_signal(xs, ys, dt_sim)
    dtheta_dt = (theta[1:] - theta[:-1]).abs() / dt_sim
    idx_bounce_detected = dtheta_dt.argmax().item()
    t_bounce_detected = (idx_bounce_detected + 1) * dt_sim
    print(f"  instant du rebond détecté (pic de |dtheta/dt|) : t={t_bounce_detected:.4f}")

    taus, fid, r_fwd, n_actifs, s_tilde = gated_holographic_resonance(theta, dt_sim, speed, omega0)
    n_total = theta.shape[0]
    compression = n_total / max(n_actifs, 1)
    print(f"\n  n_actifs (S̃_n>0) = {n_actifs} / {n_total}  (compression ×{compression:.1f})")

    idx_fid_max = fid.argmax().item()
    idx_fid_min = fid.argmin().item()
    print(f"  fidélité(tau) : max={fid.max().item():.4f} à t={taus[idx_fid_max].item():.4f}  "
          f"min={fid.min().item():.4f} à t={taus[idx_fid_min].item():.4f}")
    print(f"  écart (pic de fidélité vs vrai rebond) : "
          f"{abs(taus[idx_fid_max].item() - t_bounce_detected):.4f}")
    print(f"  fidélité au point du rebond détecté : {fid[idx_bounce_detected].item():.4f}")
    print(f"  fidélité moyenne loin du rebond (|t-t_rebond|>1.0) : "
          f"{fid[(taus - t_bounce_detected).abs() > 1.0].mean().item():.4f}")

    print("\n--- [3a] Témoin dégénéré : vol libre pur (sans rebond) ---")
    ts_f, xs_f, ys_f, bounces_f = simulate_sinai_trajectory(-8.0, 5.0, 0.0, speed, t_max=t_max_1, box_half=box_half,
                                                              disk_radius=disk_radius, dt=dt_sim, record_every=1)
    theta_f = build_direction_signal(xs_f, ys_f, dt_sim)
    _, fid_f, r_fwd_f, n_actifs_f, _ = gated_holographic_resonance(theta_f, dt_sim, speed, omega0)
    print(f"  rebonds réels = {bounces_f}  n_actifs = {n_actifs_f} / {theta_f.shape[0]}  "
          f"(attendu ≈0 -- W≈0, dégénéré par construction)")

    print("\n--- [3b] Second rebond à un instant différent (localisation suit-elle l'événement ?) ---")
    x0b, y0b, theta0b = -8.0, -1.5, 0.08
    vx0b, vy0b = speed * math.cos(theta0b), speed * math.sin(theta0b)
    t_max_b = 12.0  # horizon complet -- plus de troncature necessaire
    ts_b, xs_b, ys_b, bounces_b = simulate_sinai_trajectory(x0b, y0b, vx0b, vy0b, t_max=t_max_b, box_half=box_half,
                                                              disk_radius=disk_radius, dt=dt_sim, record_every=1)
    theta_b = build_direction_signal(xs_b, ys_b, dt_sim)
    dtheta_dt_b = (theta_b[1:] - theta_b[:-1]).abs() / dt_sim
    t_bounce_b = (dtheta_dt_b.argmax().item() + 1) * dt_sim
    taus_b, fid_b, r_fwd_b, n_actifs_b, _ = gated_holographic_resonance(theta_b, dt_sim, speed, omega0)
    idx_fid_max_b = fid_b.argmax().item()
    print(f"  rebonds réels = {bounces_b}  vrai rebond t={t_bounce_b:.4f}  "
          f"pic de fidélité à t={taus_b[idx_fid_max_b].item():.4f}  "
          f"écart={abs(taus_b[idx_fid_max_b].item() - t_bounce_b):.4f}  n_actifs={n_actifs_b}")

    print("\n=== Résumé ===")
    print(f"Compression (trajectoire [2]) : ×{compression:.1f}  (condition Gémini : ≥×100 -- "
          f"{'OUI' if compression >= 100 else 'NON'})")
    loc_ok_1 = abs(taus[idx_fid_max].item() - t_bounce_detected) < 0.5
    loc_ok_2 = abs(taus_b[idx_fid_max_b].item() - t_bounce_b) < 0.5
    print(f"Localisation du pic de fidélité sur le vrai rebond (tolérance 0.5s) : "
          f"trajectoire 1={'OUI' if loc_ok_1 else 'NON'}  trajectoire 2={'OUI' if loc_ok_2 else 'NON'}")
