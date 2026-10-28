"""⚠️ NOTATION (2026-10-28, actée avec Bertrand et Gémini) : W est réservé
au réseau de Hebb (connectivité N×N ou hétéro-associative, ex.
`spike_sinai_retrodiction_bloc2x2.py`) -- la mémoire holographique de
trajectoire (ici et dans `spike_holographic_novelty.py`/
`spike_holographic_resonance.py`/`spike_holographic_salience.py`) est M.
Ce fichier, écrit avant cette convention, utilisait encore W pour M --
variable renommée ci-dessous, prose mise à jour.

Analyse (pas un spike -- demande directe de Bertrand, 2026-10-28) :
mesurer si le recall holographique Z_fwd(τ)=M·Ω(τ) est une SUPERPOSITION
cohérente des deux directions apprises (vol libre avant/après le rebond),
ou un aiguillage net d'une mémoire à l'autre.

Contexte : mémoire holographique de trajectoire utilisée dans cette série
de spikes (`spike_holographic_salience.py`, `spike_holographic_novelty.py`) --
M ∈ C^{2×H} (bloc 2x2 présence/phase × H harmoniques du peigne). Avec
H=8 (valeur utilisée dans tous les spikes précédents) : 16 nombres
complexes. Ici H=512 (nécessaire pour une bonne résolution de lecture,
cf. `spike_holographic_novelty.py`, balayage de H) : 1024 nombres complexes
-- toujours une mémoire minuscule comparée au réseau de Hebb
hétéro-associatif de `spike_sinai_retrodiction_bloc2x2.py` (W de taille
2·1600×2=3200×2, grille spatiale complète).

Mécanisme d'écriture : surprise prédictive endogène de Gémini (validée
le 2026-10-28, `predictive_surprise_resonance`), seul mécanisme qui écrit
correctement À LA FOIS le vol libre (deux directions distinctes, une
avant et une après le rebond) ET le rebond lui-même.

Méthode de mesure de la superposition :
  Les deux directions de vol libre ξ_A=ξ(θ_avant), ξ_B=ξ(θ_après) sont
  deux vecteurs de C² (l'espace bloc 2x2) suffisamment distincts
  (Δθ≈162° ici) pour former une base non orthogonale mais inversible de
  C² (qui n'a que 2 dimensions -- on ne peut pas y mettre 3 directions
  indépendantes, mais on n'en a besoin que de 2 ici).
  Pour chaque τ, on résout [ξ_A ξ_B]·(c_A,c_B)ᵗ = Z_fwd(τ) -- décomposition
  EXACTE (système 2x2 inversible, pas une approximation). On définit
  p_A(τ)=|c_A|²/(|c_A|²+|c_B|²), p_B=1-p_A, et l'entropie de
  participation S(τ)=-p_A·ln(p_A)-p_B·ln(p_B) ∈ [0, ln2] -- 0 = recall
  pur d'une seule mémoire, ln2≈0.693 = superposition franche 50/50 des
  deux mémoires.

Sortie : courbe p_A(τ), p_B(τ), S(τ) sur toute la trajectoire, sauvegardée
en PNG -- pour voir si la zone de transition autour du rebond présente une
VRAIE fenêtre de superposition (S qui monte significativement, pas un
simple saut instantané de p_A=1 à p_B=1).

RESULTAT (2026-10-28) : NON CONCLUANT -- la mesure elle-même est polluée
  par un artefact de lecture, découvert en inspectant la figure (pas
  anticipé dans le protocole).

  Observation inattendue : p_A(τ)/p_B(τ)/S(τ) OSCILLENT RAPIDEMENT sur
  TOUTE la trajectoire, pas seulement près du rebond -- aucune "zone
  calme" de recall stable loin du rebond, contrairement à l'attente d'un
  recall classique (p_A≈1 en vol libre avant, p_B≈1 après). Vérifié
  directement (angle de Z_fwd(τ) à 6 instants loin du rebond, t=0.5 à
  4.9s) : l'angle varie de façon quasi erratique (0,86 ; 1,76 ; -1,46 ;
  -2,75 ; 1,01 ; 1,12 rad), SANS RESSEMBLER à θ_avant=0,02 rad -- la
  lecture n'est PAS un recall stable de la mémoire apprise, loin des
  points d'écriture.

  Cause diagnostiquée (balayage de H, règle des ≥3 tentatives) :
  fréquence d'oscillation de p_A mesurée loin du rebond (croisements de
  p_A=0,5 par seconde) -- H=8 : 0,7/s ; H=32 : 1,3/s ; H=128 : 11,6/s ;
  H=512 : 49,6/s. CROISSANCE DIRECTE avec H -- le peigne harmonique le
  plus riche (H=512, nécessaire pour LOCALISER le rebond, cf.
  `spike_holographic_novelty.py`) contient des fréquences jusqu'à
  512·ω₀≈161 rad/s, dont la période la plus courte (~0,039s) est
  précisément l'échelle de l'oscillation observée. C'est la même
  limite temps-fréquence que partout ailleurs dans cette série de
  spikes, sous une nouvelle forme : un peigne large-bande donne une
  résonance NETTE au point d'écriture (bon pour localiser), mais une
  lecture BRUITÉE/OSCILLANTE partout ailleurs (mauvais pour un recall
  stable) -- on ne peut pas avoir les deux à la fois avec CE mécanisme
  de lecture (projection sur un peigne global fixe).

  Conséquence directe : l'entropie de participation à la transition
  (<S>≈0,20-0,53 selon H) N'EST PAS significativement différente de
  l'entropie loin du rebond (<S>≈0,24-0,50 selon H, zone "avant" comme
  "après") -- aucune signature de superposition PROPRE au rebond ne se
  distingue du bruit d'oscillation de fond. La figure produite montre
  cette oscillation généralisée (visible à l'œil : p_A/p_B dessinent des
  boucles rapides sur toute la fenêtre ±1s, pas seulement près du rebond).

DECISION : la méthode de décomposition (base ξ_A/ξ_B, entropie de
  participation) est correcte et réutilisable, mais le MÉCANISME DE
  LECTURE (projection sur peigne global fixe, hérité de tous les spikes
  précédents de cette série) ne permet pas de répondre proprement à la
  question posée -- il faudrait une lecture LOCALE (fenêtre glissante
  autour de τ, pas une somme sur tout le domaine de fréquences), piste
  déjà identifiée mais jamais implémentée depuis le premier Spike A
  (`spike_holographic_resonance.py`, 2026-10-27). Ne pas citer ce
  résultat comme une mesure de superposition fiable -- c'est une mesure
  honnête d'un ARTEFACT, utile pour orienter la suite (lecture locale à
  construire), pas une caractérisation physique du recall.
"""
import math
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, ".")
from scripts.experiment_sinai_billiard_physics import simulate_sinai_trajectory
from scripts.spike_holographic_resonance import build_direction_signal
from scripts.spike_holographic_novelty import predictive_surprise_resonance
from scripts.spike_holographic_salience import harmonic_comb


def decompose_recall(z_fwd, xi_a, xi_b):
    """Resout [xi_a xi_b]*(c_a,c_b)^T = z_fwd(tau) pour chaque tau (systeme
    2x2 exact, pas une projection approchee). Retourne p_a,p_b,S (entropie)."""
    basis = torch.stack([xi_a, xi_b], dim=-1)  # (2,2)
    basis_inv = torch.linalg.inv(basis)  # (2,2)
    coeffs = (basis_inv @ z_fwd.T).T  # (n,2) = (c_a, c_b) par tau
    e_a = coeffs[:, 0].abs() ** 2
    e_b = coeffs[:, 1].abs() ** 2
    total = e_a + e_b + 1e-30
    p_a = e_a / total
    p_b = e_b / total
    s_entropy = -(p_a * torch.log(p_a.clamp_min(1e-12)) + p_b * torch.log(p_b.clamp_min(1e-12)))
    return p_a, p_b, s_entropy, coeffs


if __name__ == "__main__":
    print("=== Mesure de superposition dans le recall holographique ===\n")

    box_half, disk_radius, speed, dt_sim = 10.0, 3.0, 1.0, 0.001
    omega0 = 2 * math.pi * speed / (2 * box_half)
    h = 512  # resolution de lecture validee (spike_holographic_novelty.py)

    x0, y0, theta0 = -8.0, 0.3, 0.02
    vx0, vy0 = speed * math.cos(theta0), speed * math.sin(theta0)
    ts, xs, ys, bounces = simulate_sinai_trajectory(x0, y0, vx0, vy0, t_max=12.0, box_half=box_half,
                                                      disk_radius=disk_radius, dt=dt_sim, record_every=1)
    print(f"rebonds réels = {bounces}, n_échantillons = {len(ts)}")

    theta = build_direction_signal(xs, ys, dt_sim)
    dtheta_dt = (theta[1:] - theta[:-1]).abs() / dt_sim
    idx_bounce = dtheta_dt.argmax().item()
    t_bounce = (idx_bounce + 1) * dt_sim
    print(f"instant du rebond : t={t_bounce:.4f}")

    theta_avant = theta[idx_bounce - 100].item()
    theta_apres = theta[idx_bounce + 100].item()
    print(f"direction de vol libre AVANT = {theta_avant:.4f} rad  APRÈS = {theta_apres:.4f} rad  "
          f"(écart angulaire = {math.degrees(abs(theta_apres - theta_avant)):.1f}°)")

    taus, fid, etas, fam, fid_online, M = predictive_surprise_resonance(theta, dt_sim, omega0, power=2.0, h=h)

    # reconstruction Z_fwd(tau) sur toute la trajectoire, a partir du M final appris
    n = theta.shape[0]
    omega_matrix = harmonic_comb(taus, omega0, h).to(torch.complex128)
    z_fwd = (M @ omega_matrix.T).T  # (n,2)

    xi_a = (torch.tensor([1.0, math.cos(theta_avant)], dtype=torch.float64)
            + 1j * torch.tensor([0.0, math.sin(theta_avant)], dtype=torch.float64)) / math.sqrt(2)
    xi_b = (torch.tensor([1.0, math.cos(theta_apres)], dtype=torch.float64)
            + 1j * torch.tensor([0.0, math.sin(theta_apres)], dtype=torch.float64)) / math.sqrt(2)

    p_a, p_b, s_entropy, coeffs = decompose_recall(z_fwd, xi_a, xi_b)

    # garde-fou : la decomposition doit reconstruire z_fwd exactement (systeme 2x2 inversible)
    basis = torch.stack([xi_a, xi_b], dim=-1)
    recon = (basis @ coeffs.T).T
    residual = (recon - z_fwd).abs().max().item()
    print(f"\nrésidu de reconstruction (doit être ~0, système exact) : {residual:.2e}")

    mask_avant = (taus < t_bounce - 1.0) & (taus > 1.0)
    mask_apres = taus > t_bounce + 1.0
    mask_transition = (taus > t_bounce - 0.05) & (taus < t_bounce + 0.05)

    print(f"\n<p_A> vol libre AVANT (loin du rebond) : {p_a[mask_avant].mean().item():.4f}  "
          f"(attendu proche de 1 -- recall pur de la mémoire A)")
    print(f"<p_B> vol libre APRÈS (loin du rebond)  : {p_b[mask_apres].mean().item():.4f}  "
          f"(attendu proche de 1 -- recall pur de la mémoire B)")
    print(f"<S> vol libre AVANT  : {s_entropy[mask_avant].mean().item():.4f}  (max possible = {math.log(2):.4f})")
    print(f"<S> vol libre APRÈS  : {s_entropy[mask_apres].mean().item():.4f}")
    print(f"<S> fenêtre de transition (±0.05s autour du rebond) : {s_entropy[mask_transition].mean().item():.4f}  "
          f"max dans cette fenêtre = {s_entropy[mask_transition].max().item():.4f}")
    idx_s_max = s_entropy.argmax().item()
    print(f"\npic d'entropie GLOBAL (superposition maximale) : S={s_entropy[idx_s_max].item():.4f} "
          f"à t={taus[idx_s_max].item():.4f}  (écart au rebond={abs(taus[idx_s_max].item() - t_bounce):.4f}s)")

    print("\n--- Diagnostic : l'oscillation de p_A/p_B loin du rebond est-elle un artefact du peigne ? ---")
    print("  (balayage de H -- règle des ≥3 tentatives -- fréquence de croisement p_A=0.5 loin du rebond)")
    for h_test in [8, 32, 128, 512]:
        taus_t, _, _, _, _, w_t = predictive_surprise_resonance(theta, dt_sim, omega0, power=2.0, h=h_test)
        om_t = harmonic_comb(taus_t, omega0, h_test).to(torch.complex128)
        z_t = (w_t @ om_t.T).T
        p_a_t, p_b_t, s_t, _ = decompose_recall(z_t, xi_a, xi_b)
        crossings = ((p_a_t[mask_avant][:-1] - 0.5) * (p_a_t[mask_avant][1:] - 0.5) < 0).sum().item()
        duration = (taus_t[mask_avant][-1] - taus_t[mask_avant][0]).item()
        print(f"  H={h_test:4d} : <S>avant={s_t[mask_avant].mean().item():.3f}  "
              f"<S>après={s_t[mask_apres].mean().item():.3f}  "
              f"<S>transition={s_t[(taus_t > t_bounce - 0.05) & (taus_t < t_bounce + 0.05)].mean().item():.3f}  "
              f"oscillations p_A/s (loin du rebond)={crossings / duration:.1f}")
    print("\n  -> la fréquence d'oscillation croît avec H (0.7/s à H=8, jusqu'à 49.6/s à H=512) -- la\n"
          "  plus haute harmonique du peigne (H·ω₀) fixe directement l'échelle de temps de cette\n"
          "  oscillation (période ≈ 2π/(H·ω₀)) -- ce N'EST PAS une signature physique du recall,\n"
          "  c'est un artefact du peigne large-bande nécessaire à la localisation. <S>transition\n"
          "  n'est PAS significativement différente de <S>avant/après à aucun H testé -- pas de\n"
          "  signature de superposition propre au rebond qui se distingue de ce bruit de fond.")

    # --- figure ---
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    window = (taus > t_bounce - 1.0) & (taus < t_bounce + 1.0)
    ax = axes[0]
    ax.plot(taus[window].numpy(), p_a[window].numpy(), label="p_A (mémoire \"avant\")", color="#1f6feb")
    ax.plot(taus[window].numpy(), p_b[window].numpy(), label="p_B (mémoire \"après\")", color="#d1242f")
    ax.axvline(t_bounce, color="gray", linestyle="--", linewidth=1, label="rebond réel")
    ax.set_ylabel("contribution relative (p_A, p_B)")
    ax.set_title("Recall holographique autour du rebond : superposition des deux mémoires de vol libre")
    ax.legend(loc="center left")
    ax.set_ylim(-0.05, 1.05)

    ax2 = axes[1]
    ax2.plot(taus[window].numpy(), s_entropy[window].numpy(), color="#8250df", label="entropie de participation S(τ)")
    ax2.axhline(math.log(2), color="gray", linestyle=":", linewidth=1, label="max (superposition 50/50)")
    ax2.axvline(t_bounce, color="gray", linestyle="--", linewidth=1)
    ax2.set_xlabel("temps τ (s)")
    ax2.set_ylabel("entropie S(τ) [nats]")
    ax2.legend(loc="upper right")

    fig.tight_layout()
    out_path = "docs/results/holographic_recall_superposition_2026-10-28.png"
    fig.savefig(out_path, dpi=150)
    print(f"\nfigure sauvegardée : {out_path}")
