"""Spike -- hermitian : résonance holographique localise le rebond sans
qu'un temps t1 ne soit spécifié (billard de Sinai, 2026-10-27).

Branche explore/hermitian-holographic-resonance, cf. simulations/CLAUDE.md.
Suite de la proposition de Gémini (peigne de fréquences incommensurables,
holographie spatio-temporelle) et des corrections de Bertrand : le rebond
est un point de FORTE CONTRAINTE CAUSALE (la loi de réflexion fixe la
conséquence de façon rigide), pas un point où dθ/dt→0 littéralement (au
contraire, θ(t) y est discontinue -- la dérivée y diverge, pas s'annule).

Portée réduite pour ce premier spike (canal direction seul, sans la grille
spatiale -- la question porte sur le signal temps-fréquence lui-même, pas
encore sur l'intégration avec les îles spatiales bloc 2x2 déjà validées) :
  ξ(τ) = (1, e^{iθ(τ)})/√2 ∈ C²          (bloc 2x2, direction instantanée)
  Ω(τ) = (1/√H)·(e^{iω₁τ},...,e^{iω_H τ}) ∈ C^H   (peigne incommensurable)
  M = Σ_n ξ(τₙ)·Ω(τₙ)† ∈ C^{2×H}          (holographie sur UNE trajectoire)
  Z_fwd(τ) = M·Ω(τ) ∈ C²                  (reconstruction holographique)

Question (binaire) : la fidélité de reconstruction
fid(τ)=Re⟨ξ(τ)|Z_fwd(τ)⟩/(‖ξ(τ)‖‖Z_fwd(τ)‖) et/ou la cohérence propre de
Z_fwd (R_fwd(τ)=|Z_fwd,1(τ)|/|Z_fwd,0(τ)|) présentent-elles une signature
distincte (pic, chute, discontinuité) exactement à l'instant du vrai
rebond -- sans qu'aucun t1 n'ait été fourni au système -- par opposition au
vol libre où aucune signature de ce type n'est attendue ?

Garde-fou descriptif (pas un critère pass/fail, cf. discussion avec
Bertrand -- la détection de bord par une décomposition temps-fréquence est
un fait générique, pas une réfutation en soi) : comparer la position du
pic/de la chute à celle du rebond réel ET à |dθ/dt| calculé en différences
finies, pour caractériser la relation, pas pour disqualifier le résultat.

Protocole de test minimal :
  [1] Fidélité/cohérence sur UNE trajectoire à 1 rebond propre (12000
      échantillons, dt=0.001), H=8 harmoniques incommensurables
      (multiples de fréquences irrationnelles : √2,√3,√5,√7,√11,√13,√17,√19).
  [2] Localisation du pic/de la chute le plus marqué, comparée à l'instant
      réel du rebond (détecté indépendamment via |dθ/dt| en différences
      finies).
  [3] Comparaison qualitative à un segment de vol libre équivalent (même
      durée, sans rebond) -- la signature ne doit PAS apparaître là.

RESULTAT (2026-10-27) : NON -- infirmé, 5 tentatives (règle des ≥3 avant
  stop respectée, puis dépassée pour être sûr), aucune convergence.
  Balayage de omega_base sur 3 ordres de grandeur (0,5 à 500) : dans
  TOUS les cas, l'écart-type de fidélité au rebond est statistiquement
  indiscernable du vol libre (ex. 0,474 vs 0,485 à omega_base=5 ; 0,492
  vs 0,502 à omega_base=100) -- aucune signature distinctive. La
  position du minimum de fidélité ne converge jamais vers le vrai
  rebond (écarts de 1,7 à 5,0 s sur une fenêtre de 12 s, sans tendance).

  Cause probable, diagnostiquée (pas seulement constatée) : M=Σₙξ(τₙ)
  Ω(τₙ)† intègre sur la DURÉE ENTIÈRE de la trajectoire (12000
  échantillons) avec seulement H=8 fréquences fixes -- une corrélation
  GLOBALE, pas une fenêtre glissante locale. Par le compromis temps-
  fréquence standard (principe d'incertitude), H=8 fréquences fixes ne
  peuvent PAS localiser un événement transitoire dans le temps, quel
  que soit leur réglage -- ce n'est pas un problème de calibration de
  omega_base (déjà écarté par le balayage), c'est une limite structurelle
  de la construction telle que spécifiée par Gémini (corrélation globale
  sur toute la trajectoire, pas une transformée temps-fréquence
  localisée de type ondelette/STFT à fenêtre glissante).

DECISION : la construction holographique globale (telle que proposée)
  est INFIRMÉE pour cette tâche -- bloquée, pas à ajuster davantage dans
  ce spike. Deux reformulations possibles, non engagées ici : (a) une
  vraie transformée localisée (fenêtre glissante autour de chaque τ, pas
  une somme sur toute la trajectoire), ou (b) un H beaucoup plus grand
  (proche d'une base complète). Spike B (oracle bidirectionnel) ne
  dépend PAS de ce mécanisme -- il réutilise la rétrodiction discrète
  déjà validée (spike précédent) + simulation physique réelle, pas la
  résonance holographique continue -- peut donc procéder indépendamment
  de cette infirmation.
"""
import math
import sys

import torch

sys.path.insert(0, ".")
from scripts.experiment_sinai_billiard_physics import simulate_sinai_trajectory

H_HARMONICS = 8
IRRATIONAL_RATIOS = [math.sqrt(p) for p in [2, 3, 5, 7, 11, 13, 17, 19]]


def build_direction_signal(xs, ys, dt_sample):
    """theta(tau) par differences finies de position -- evite de modifier
    le moteur physique deja valide, suffisant pour un signal de direction.

    dtype=float64 explicite (correctif 2026-10-28, cf. spike_holographic_salience) :
    torch.tensor(xs) castait implicitement en float32 -- a |x|~8 avec des
    deplacements par pas ~1e-3, la precision float32 (~1e-6 absolue) est
    assez grande pour contaminer significativement le dx/dy par pas, d'ou
    un bruit d'angle artificiel qui, une fois divise par dt dans la
    saillance, saturait tanh et simulait une avalanche de "rebonds" qui
    n'existaient pas dans la trajectoire physique reelle."""
    xs_t = torch.tensor(xs, dtype=torch.float64)
    ys_t = torch.tensor(ys, dtype=torch.float64)
    dx = xs_t[1:] - xs_t[:-1]
    dy = ys_t[1:] - ys_t[:-1]
    theta = torch.atan2(dy, dx)
    return theta  # (N-1,)


def holographic_resonance(theta, dt_sample, omega_base=20.0, h=H_HARMONICS):
    n = theta.shape[0]
    taus = torch.arange(n) * dt_sample
    xi = torch.stack([torch.ones(n), torch.exp(1j * theta)], dim=-1) / math.sqrt(2)  # (n,2)

    omegas = torch.tensor(IRRATIONAL_RATIOS[:h]) * omega_base
    omega_matrix = torch.exp(1j * torch.outer(taus, omegas)) / math.sqrt(h)  # (n,H)

    M = xi.T.to(torch.complex128) @ omega_matrix.conj().to(torch.complex128)  # (2,H) = sum_n xi(n) outer omega(n)^*
    z_fwd = (M @ omega_matrix.T.to(torch.complex128)).T  # (n,2) : Z_fwd(tau_n) pour chaque echantillon

    fid = (xi.conj() * z_fwd).sum(dim=-1).real / (xi.norm(dim=-1) * z_fwd.norm(dim=-1) + 1e-30)
    r_fwd = z_fwd[:, 1].abs() / (z_fwd[:, 0].abs() + 1e-30)
    return taus, fid, r_fwd


if __name__ == "__main__":
    print("=== Spike -- résonance holographique (peigne incommensurable) ===\n")

    x0, y0 = -8.0, 0.3
    theta0 = 0.02
    speed = 1.0
    vx0, vy0 = speed * math.cos(theta0), speed * math.sin(theta0)
    dt_sim = 0.001

    print("--- [1]+[2] Trajectoire avec 1 rebond ---")
    ts, xs, ys, bounces = simulate_sinai_trajectory(x0, y0, vx0, vy0, t_max=12.0, box_half=10.0,
                                                      disk_radius=3.0, dt=dt_sim, record_every=1)
    print(f"  rebonds réels = {bounces}, n_échantillons = {len(ts)}")

    theta = build_direction_signal(xs, ys, dt_sim)
    dtheta_dt = (theta[1:] - theta[:-1]).abs() / dt_sim
    idx_bounce_detected = dtheta_dt.argmax().item()
    t_bounce_detected = (idx_bounce_detected + 1) * dt_sim
    print(f"  instant du rebond détecté (pic de |dtheta/dt|) : t={t_bounce_detected:.4f}  "
          f"|dtheta/dt|_max={dtheta_dt.max().item():.2f}")

    taus, fid, r_fwd = holographic_resonance(theta, dt_sim)

    idx_fid_min = fid.argmin().item()
    idx_r_max = r_fwd.argmax().item()
    idx_r_min = r_fwd.argmin().item()
    print(f"\n  fidélité(tau) : min={fid.min().item():.4f} à t={taus[idx_fid_min].item():.4f}  "
          f"(moyenne hors rebond={fid.mean().item():.4f})")
    print(f"  R_fwd(tau)    : max={r_fwd.max().item():.4f} à t={taus[idx_r_max].item():.4f}  "
          f"min={r_fwd.min().item():.4f} à t={taus[idx_r_min].item():.4f}")
    print(f"  écart (instant détecté par fidélité min vs vrai rebond) : "
          f"{abs(taus[idx_fid_min].item() - t_bounce_detected):.4f}")

    print("\n--- [3] Comparaison avec un segment de vol libre (même durée, sans rebond) ---")
    ts_f, xs_f, ys_f, bounces_f = simulate_sinai_trajectory(-8.0, 5.0, 0.0, speed, t_max=12.0, box_half=10.0,
                                                              disk_radius=3.0, dt=dt_sim, record_every=1)
    print(f"  rebonds réels (vol libre) = {bounces_f}")
    theta_f = build_direction_signal(xs_f, ys_f, dt_sim)
    taus_f, fid_f, r_fwd_f = holographic_resonance(theta_f, dt_sim)
    print(f"  fidélité(tau) vol libre : min={fid_f.min().item():.4f}  moyenne={fid_f.mean().item():.4f}  "
          f"écart-type={fid_f.std().item():.6f}")
    print(f"  R_fwd(tau) vol libre    : max={r_fwd_f.max().item():.4f}  min={r_fwd_f.min().item():.4f}  "
          f"écart-type={r_fwd_f.std().item():.6f}")

    print(f"\n=== Résumé ===")
    print(f"Rebond réel  : fidélité min={fid.min().item():.4f}  écart-type fidélité={fid.std().item():.6f}")
    print(f"Vol libre    : fidélité min={fid_f.min().item():.4f}  écart-type fidélité={fid_f.std().item():.6f}")
    print(f"Signature au rebond nettement plus marquée que le bruit de fond du vol libre : "
          f"{'OUI' if (fid.mean()-fid.min()) > 10*fid_f.std() else 'NON/AMBIGU'}")
