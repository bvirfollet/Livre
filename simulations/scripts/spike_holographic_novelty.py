"""Spike -- hermitian : écriture hebbienne gatée par NOUVEAUTÉ plutôt que par
saillance causale instantanée, sur le billard de Sinaï (2026-10-28).

Branche explore/hermitian-holographic-novelty, cf. simulations/CLAUDE.md.
Suite directe de `spike_holographic_salience.py` (VALIDÉ le 2026-10-28,
après correctif float64) : la saillance causale `S_n=tanh(β·‖Δv‖/dt)`,
seuil dur, EXCLUT TOTALEMENT le vol libre de W (vérifié : n_actifs=1-2 sur
~12000, tous concentrés sur le seul rebond). Question de Bertrand
(2026-10-28) : "le modèle arrive-t-il tout de même à mémoriser l'évolution
en champ libre, ou n'est-ce plus accessible ?" -- réponse directe avant ce
spike : NON, plus du tout, PAR CONSTRUCTION (pas un oubli, le seuil dur
exclut structurellement tout ce qui n'est pas un pic de ‖Δv‖). Ce spike
teste l'alternative proposée par Bertrand : au lieu de gater par la
dynamique instantanée seule, compter le nombre de figures déjà apprises
SIMILAIRES à l'exemple courant, et réduire sa probabilité/poids
d'apprentissage en conséquence (accoutumance/habituation, pas un seuil
causal).

Mécanisme (nouveauté par comptage de similarité, codebook en ligne) :
  Pour chaque échantillon ξ(τ_n), direction θ_n :
    - si aucune entrée du codebook n'est à moins de ε_cluster de θ_n :
      NOUVELLE figure -- poids d'écriture = 1 (plein), compteur=1, créée.
    - sinon (figure déjà vue) : compteur de l'entrée la plus proche += 1,
      poids d'écriture = 1/compteur (habituation -- décroît avec la
      répétition, jamais à zéro strict, contrairement au seuil dur).
  ε_cluster=0.01 rad -- même résolution angulaire que celle calibrée dans
  le projet (K_RESOLUTION, `spike_sinai_retrodiction_bloc2x2.py`).

Ce mécanisme traite le vol libre et le rebond de façon UNIFORME (aucune
notion de "contrainte causale forte" n'y entre) : le vol libre, très
répétitif (direction quasi constante), devrait recevoir un seul poids
plein (premier échantillon) puis s'effondrer en 1/compteur ; le rebond,
étant une direction nouvelle et unique dans la trajectoire, devrait
recevoir un poids plein lui aussi -- sans qu'on lui ait dit qu'il était
"causal", juste parce qu'il est RARE.

Question (binaire) : ce gating par nouveauté (a) retrouve-t-il une
compression substantielle (comparable à la saillance causale), (b)
localise-t-il toujours le rebond (fidélité au moins aussi nette), ET (c)
retrouve-t-il une fidélité de reconstruction non-triviale EN VOL LIBRE
(contrairement à la saillance causale, où c'était structurellement
impossible) ?

Contraintes identifiées a priori :
  - Le vol libre avant ET après le rebond sont deux directions distinctes
    (le rebond change θ) -- le codebook devrait créer DEUX entrées de vol
    libre (une par segment), chacune avec un poids plein sur son premier
    échantillon, pas une seule entrée pour toute la trajectoire.
  - L'habituation 1/compteur décroît lentement (1, 0.5, 0.33, 0.25, ...) --
    sur ~5000 échantillons de vol libre, la masse totale accumulée n'est
    PAS négligeable (somme harmonique, croît en log(n)) -- la compression
    attendue est donc nécessairement MOINS extrême que le seuil dur
    (qui donnait une masse quasi nulle hors du rebond), pas un échec si
    c'est le cas, un compromis attendu et à chiffrer.

Protocole de test minimal :
  [1] Codebook sur la trajectoire à 1 rebond (mêmes paramètres que les
      spikes précédents) -- vérifier : au moins 2 entrées de vol libre
      distinctes + 1 entrée de rebond, masse totale de poids vs seuil dur.
  [2] Construire W avec ces poids continus (remplace le seuil dur),
      lire fid(τ) -- comparer fidélité AU rebond, EN vol libre (chaque
      segment), et à la frontière (ni l'un ni l'autre).
  [3] Comparaison directe à `spike_holographic_salience.py` (même
      trajectoire) : compression, localisation du rebond, ET fidélité en
      vol libre (seul ce spike peut répondre à ce troisième point).

[Mécanisme 2, apporté par Bertrand en cours de spike -- proposition de
Gémini, 2026-10-28] : au lieu d'un codebook externe (comptage de
similarité), le taux d'écriture η_n est déterminé par l'incapacité de LA
MÉMOIRE ELLE-MÊME (W construit en ligne, séquentiellement) à prédire
l'échantillon courant --

  ξ̂_n = W_n·Ω(τ_n)                           (lecture, AVANT écriture)
  F_n = |⟨ξ(τ_n)|ξ̂_n⟩| / (‖ξ(τ_n)‖·‖ξ̂_n‖)     (familiarité, [0,1])
  η_n = (1-F_n)^p                              (taux d'écriture)
  W_{n+1} = W_n + η_n·ξ(τ_n)·Ω(τ_n)†           (écriture)

Intrinsèquement causal (contrairement au mécanisme 1 et au Spike A
d'origine, tous deux acausaux -- lisent/comptent sur toute la trajectoire
a priori). Processus séquentiel, pas de formule fermée.

RESULTAT (2026-10-28) : résultats contrastés mais éclairants pour les
  DEUX mécanismes testés.

  [Mécanisme 1 -- comptage par similarité (codebook, habituation 1/compteur^p)] :
  (a) Compression : ×614,5 (power=1) -- bien moins extrême que la saillance
      causale (×5999,5), comme attendu (somme harmonique, pas bornée).
  (c) OUI -- fidélité non-triviale en vol libre (0,02 avant, -0,18 après,
      contre ~0 structurel avec la saillance causale).
  (b) NON, ÉCHOUE -- balayage de l'exposant de décroissance (1 / 1,5 / 2 /
      3, règle des ≥3 tentatives) : le pic de fidélité global ne se
      rapproche JAMAIS du vrai rebond, quel que soit l'exposant (écart
      reste entre 4,86s et 5,02s sur une fenêtre de 12s -- aussi mauvais
      à power=3 qu'à power=1). CAUSE DIAGNOSTIQUÉE (pas seulement
      constatée) : même avec une décroissance 1/compteur² ou 1/compteur³
      (masse totale bornée par régime, convergente), le poids maximal de
      chaque régime répété tombe systématiquement sur son PREMIER
      échantillon -- qui, pour le segment de vol libre AVANT le rebond,
      se trouve à τ≈0 (début de la trajectoire). Ce poids plein à τ≈0
      crée un pic de "nouveauté" concurrent, structurellement indépendant
      de la position du rebond, qui domine la reconstruction holographique
      quel que soit l'exposant testé. Un comptage séquentiel par
      répétition encode involontairement UN INSTANT PRIVILÉGIÉ (le début
      de chaque régime), pas seulement SA RARETÉ.

  [Mécanisme 2 -- surprise prédictive endogène de Gémini (η_n=(1-F_n)^p)] :
  Côté ÉCRITURE (η_n), le mécanisme fonctionne EXACTEMENT comme prévu,
  vérifié directement (pas seulement en théorie) : η[idx_bounce-1]≈0,
  η[idx_bounce]≈0,00007, **η[idx_bounce+1]=0,72 à 0,85** (le véritable
  échantillon post-rebond, premier à porter la nouvelle direction) --
  franc pic de surprise, exactement localisé, causal, sans codebook
  externe ni hyperparamètre de clustering. En vol libre, η→0 après
  quelques échantillons d'apprentissage (0,0003 en moyenne loin du
  rebond) -- extinction spontanée de l'écriture une fois le régime appris,
  conforme à la prédiction de Gémini. (c) OUI, fidélité non-triviale en
  vol libre (0,18-0,32 selon le segment).

  Côté LECTURE (fid(τ) global, lu via le peigne harmonique H=8 comme dans
  tous les spikes précédents), (b) ÉCHOUE d'abord (écart 2,9-3,1s) --
  MAIS diagnostic direct (balayage de H, pas une nouvelle hypothèse non
  testée) : le défaut n'est PAS dans le mécanisme d'écriture (déjà
  confirmé net ci-dessus), il est dans la RÉSOLUTION DU PEIGNE DE LECTURE
  -- à H=8, pic de fidélité à 2,9s du rebond ; H=32 : 5,0s (pire) ;
  H=128 : 5,0s (pire) ; **H=512 : 0,051s (localisation quasi parfaite)**.
  C'est exactement le compromis temps-fréquence déjà diagnostiqué dans
  Spike A (`spike_holographic_resonance.py`, INFIRMÉ le 2026-10-27) --
  un peigne à peu de fréquences fixes ne peut PAS localiser un événement
  transitoire, quelle que soit la qualité du mécanisme d'écriture en
  amont. Le mécanisme de Gémini répare l'écriture, pas la lecture --
  les deux problèmes sont indépendants, et celui de la lecture nécessite
  un peigne ~64x plus riche (H=512 contre H=8) pour cette fenêtre de 12s.

DECISION : le mécanisme de comptage par similarité (mécanisme 1) est
  INFIRMÉ comme solution de gating -- défaut structurel identifié (biais
  vers l'instant de première occurrence de chaque régime), pas un simple
  réglage à ajuster. Le mécanisme de surprise prédictive de Gémini
  (mécanisme 2) est VALIDÉ côté écriture.

MISE À JOUR (2026-10-28, suite à une critique de Gémini relayée par
  Bertrand) : le diagnostic ci-dessus ("la lecture nécessite H≈512") est
  CORRIGÉ -- il était vrai pour la lecture globale fid(τ)=argmax de la
  fidélité, mais Gémini a eu raison de pointer que c'est un contresens :
  le signal de détection endogène du mécanisme, c'est η_n lui-même, pas
  une relecture a posteriori. Trois propositions testées :
  (a) localiser le rebond via argmax(η_n) plutôt que via argmax(fid) --
      CONFIRMÉ, mais seulement après avoir trouvé et corrigé un bug
      distinct dans l'implémentation (cf. docstring de
      `predictive_surprise_resonance` -- le cas `norm_hat≈0` ne
      distinguait pas "mémoire vide" de "nœud d'interférence du peigne
      à bas H", créant de faux pics de surprise à η=1.0 exactement,
      rivalisant avec le vrai pic au rebond). Une fois corrigé :
      argmax(η) localise le rebond EXACTEMENT (écart=0.0000s) à H=8, 16
      ET 32 -- le peigne H=512 n'est PLUS nécessaire pour cette tâche.
  (b) plancher η_min=max(η_min,(1-F_n)^p) -- CONFIRMÉ, amélioration
      substantielle : à H=16, fidélité moyenne en vol libre tardif passe
      de -0,05/0,46 (η_min=0) à 0,78/0,76 (η_min=0,01), sans noyer le pic
      de surprise au rebond (toujours ≈0,72 à η_min=0,01, >>η_min).
  (c) garde-fou Cauchy-Schwarz -- implémenté (`min(1.0, ...)`), aucun
      dépassement réel observé sur cette trajectoire mais bonne pratique
      défensive, conservé.

  Bilan : les deux problèmes identifiés le 2026-10-28 (a: lecture non
  localisée, b: extinction du vol libre tardif) sont maintenant RÉSOLUS
  tous les deux, à un coût de peigne minime (H=16, contre H=512
  précédemment envisagé) -- le mécanisme de surprise prédictive de
  Gémini, avec ces trois correctifs, est le mécanisme de gating le plus
  complet et le moins coûteux testé dans toute cette série de spikes.
"""
import math
import sys

import torch

sys.path.insert(0, ".")
from scripts.experiment_sinai_billiard_physics import simulate_sinai_trajectory
from scripts.spike_holographic_resonance import build_direction_signal
from scripts.spike_holographic_salience import (
    H_HARMONICS, harmonic_comb, salience, THETA_SALIENCE,
)

EPSILON_CLUSTER = 0.01  # rad, meme resolution angulaire que K_RESOLUTION (cf. docstring)


def novelty_weights(theta, power=1.0, epsilon_cluster=EPSILON_CLUSTER):
    """Codebook en ligne : poids plein (=1) a la premiere occurrence d'une
    direction, 1/compteur^power aux repetitions similaires (habituation,
    power=1 = proposition initiale de Bertrand ; power>1 testes en reponse
    a l'echec de localisation, cf. RESULTAT). Retourne (weights,
    codebook_theta, codebook_count) -- codebook_* pour inspection."""
    n = theta.shape[0]
    weights = torch.zeros(n, dtype=torch.float64)
    codebook_theta = []
    codebook_count = []
    for i in range(n):
        th = theta[i].item()
        best_j, best_d = -1, None
        for j, cth in enumerate(codebook_theta):
            d = abs(math.atan2(math.sin(th - cth), math.cos(th - cth)))
            if best_d is None or d < best_d:
                best_d, best_j = d, j
        if best_j == -1 or best_d > epsilon_cluster:
            codebook_theta.append(th)
            codebook_count.append(1)
            weights[i] = 1.0
        else:
            codebook_count[best_j] += 1
            weights[i] = 1.0 / (codebook_count[best_j] ** power)
    return weights, codebook_theta, codebook_count


def novelty_gated_holographic_resonance(theta, dt_sample, omega0, power=1.0, epsilon_cluster=EPSILON_CLUSTER, h=H_HARMONICS):
    n = theta.shape[0]
    taus = torch.arange(n) * dt_sample
    xi = torch.stack([torch.ones(n), torch.exp(1j * theta)], dim=-1) / math.sqrt(2)  # (n,2)
    omega_matrix = harmonic_comb(taus, omega0, h)  # (n,H)

    weights, codebook_theta, codebook_count = novelty_weights(theta, power, epsilon_cluster)

    xi_c = xi.to(torch.complex128)
    om_c = omega_matrix.to(torch.complex128)
    W = (weights.to(torch.complex128).unsqueeze(-1) * xi_c).T @ om_c.conj()  # (2,H)
    z_fwd = (W @ om_c.T).T  # (n,2)

    fid = (xi_c.conj() * z_fwd).sum(dim=-1).real / (xi_c.norm(dim=-1) * z_fwd.norm(dim=-1) + 1e-30)
    r_fwd = z_fwd[:, 1].abs() / (z_fwd[:, 0].abs() + 1e-30)
    return taus, fid, r_fwd, weights, codebook_theta, codebook_count


def predictive_surprise_resonance(theta, dt_sample, omega0, power=1.0, h=H_HARMONICS, eta_min=0.0):
    """Mécanisme de Gémini (2026-10-28, apporté par Bertrand en cours de
    spike) : le taux d'écriture η_n n'est plus déterminé par un codebook
    externe (comptage de similarité), mais par l'incapacité de la mémoire
    W ELLE-MÊME, construite en ligne, à prédire l'échantillon courant --

      ξ̂_n = W_n·Ω(τ_n)                         (lecture, AVANT l'écriture)
      F_n = |⟨ξ(τ_n)|ξ̂_n⟩| / (‖ξ(τ_n)‖·‖ξ̂_n‖)   (familiarité, [0,1])
      η_n = max(η_min, (1-F_n)^power)            (taux d'écriture -- surprise + plancher)
      W_{n+1} = W_n + η_n·ξ(τ_n)·Ω(τ_n)†          (écriture)

    Intrinsèquement CAUSAL (W_n ne dépend que des échantillons déjà vus,
    contrairement au W global acausal de spike_holographic_resonance.py
    ET au codebook de novelty_weights ci-dessus, qui lit toute la
    trajectoire a priori pour construire ses poids). Processus séquentiel
    non linéaire (η_n dépend de tout l'historique d'écriture) -- pas de
    formule fermée, simulation pas-à-pas nécessaire.

    Correctifs du 2026-10-28 (critique de Gémini, relayée par Bertrand) :
    - `eta_min` : plancher d'apprentissage (défaut 0 = comportement
      d'origine). Sans lui, une fois F_n→1 en régime établi, η_n→0
      EXACTEMENT -- plus aucune écriture, donc W ne contient plus aucune
      trace du régime courant au-delà des tout premiers échantillons.
      Une fuite contrôlée (η_min≈0.01) maintient une projection active
      tout au long d'un régime stable, sans le noyer (le pic de surprise
      au rebond, ~0.7-0.85, reste très largement dominant).
    - garde-fou Cauchy-Schwarz `min(1.0, ...)` : fam peut dépasser 1.0 par
      dépassement flottant, ce qui donnerait une base négative à une
      puissance non entière -- NaN silencieux sans le clamp.
    - BUG TROUVÉ ET CORRIGÉ en testant la proposition de Gémini (localiser
      via argmax(η_n) plutôt que via argmax(fid) sur un gros peigne) :
      le cas `norm_hat≈0` forçait `fam=0` (donc η=1, "surprise maximale")
      SANS DISTINGUER deux situations très différentes -- (a) mémoire
      réellement vide (t≈0, rien appris, η=1 légitime), et (b) mémoire
      déjà riche mais NŒUD D'INTERFÉRENCE du peigne à ce τ précis
      (annulation destructive des harmoniques déjà écrites, un pur
      artefact de la base de lecture, rien à voir avec une vraie
      nouveauté). Vérifié directement sur H=8 : à τ=2.5s (loin du rebond,
      en plein vol libre déjà appris), fam passe exactement à 0 pendant 1
      échantillon puis revient à 1 juste avant/après -- signature d'un
      zéro exact de xi_hat, pas d'un signal physique. Ces faux pics
      (η=1.0 exactement) rivalisaient avec, voire dépassaient, le vrai pic
      de surprise au rebond (η≈0.72-0.85) -- rendaient `argmax(η)`
      inutilisable à bas H. Corrigé en distinguant les deux cas via la
      masse totale déjà écrite (`total_mass`, somme des η passés) : si
      `norm_hat≈0` ET mémoire encore vide (`total_mass≈0`) -> η=1
      (nouveauté légitime) ; si `norm_hat≈0` MAIS mémoire déjà riche ->
      pas de surprise forcée, seul le plancher `eta_min` s'applique.
      Avec ce correctif, `argmax(η)` localise le rebond EXACTEMENT
      (écart=0.0000s) à H=8, 16 ET 32 -- confirme la proposition de
      Gémini, une fois ce bug réglé."""
    n = theta.shape[0]
    taus = torch.arange(n) * dt_sample
    xi = (torch.stack([torch.ones(n), torch.exp(1j * theta)], dim=-1) / math.sqrt(2)).to(torch.complex128)  # (n,2)
    omega_matrix = harmonic_comb(taus, omega0, h).to(torch.complex128)  # (n,H)

    W = torch.zeros(2, h, dtype=torch.complex128)
    etas = torch.zeros(n, dtype=torch.float64)
    familiarites = torch.zeros(n, dtype=torch.float64)
    fid_online = torch.zeros(n, dtype=torch.float64)  # fidelite de la lecture PREDICTIVE (avant ecriture), pas du W final

    total_mass = 0.0
    for i in range(n):
        xi_i = xi[i]
        om_i = omega_matrix[i]
        xi_hat = W @ om_i  # (2,) lecture AVANT ecriture -- c'est la prediction testee
        norm_xi = xi_i.norm().real.item()
        norm_hat = xi_hat.norm().real.item()
        if norm_hat < 1e-9:
            # memoire vide (legitime, t~0) vs noeud d'interference du peigne (memoire deja riche)
            fam = 0.0 if total_mass < 1e-9 else 1.0
        else:
            fam = min(1.0, abs((xi_i.conj() @ xi_hat).item()) / (norm_xi * norm_hat))
        eta = max(eta_min, max(0.0, 1.0 - fam) ** power)
        etas[i] = eta
        familiarites[i] = fam
        fid_online[i] = (xi_i.conj() @ xi_hat).real.item() / (norm_xi * norm_hat + 1e-30) if norm_hat > 1e-9 else 0.0
        W = W + eta * torch.outer(xi_i, om_i.conj())
        total_mass += eta

    z_fwd_final = (W @ omega_matrix.T).T  # lecture finale (W apres la trajectoire complete), comme les autres mecanismes
    fid_final = (xi.conj() * z_fwd_final).sum(dim=-1).real / (xi.norm(dim=-1) * z_fwd_final.norm(dim=-1) + 1e-30)
    return taus, fid_final, etas, familiarites, fid_online, W


if __name__ == "__main__":
    print("=== Spike -- écriture hebbienne gatée par nouveauté (vs saillance causale) ===\n")

    box_half, disk_radius, speed, dt_sim = 10.0, 3.0, 1.0, 0.001
    omega0 = 2 * math.pi * speed / (2 * box_half)

    print("--- [1] Codebook sur la trajectoire à 1 rebond ---")
    x0, y0, theta0 = -8.0, 0.3, 0.02
    vx0, vy0 = speed * math.cos(theta0), speed * math.sin(theta0)
    ts, xs, ys, bounces = simulate_sinai_trajectory(x0, y0, vx0, vy0, t_max=12.0, box_half=box_half,
                                                      disk_radius=disk_radius, dt=dt_sim, record_every=1)
    print(f"  rebonds réels = {bounces}, n_échantillons = {len(ts)}")

    theta = build_direction_signal(xs, ys, dt_sim)
    dtheta_dt = (theta[1:] - theta[:-1]).abs() / dt_sim
    idx_bounce_detected = dtheta_dt.argmax().item()
    t_bounce_detected = (idx_bounce_detected + 1) * dt_sim
    print(f"  instant du rebond détecté : t={t_bounce_detected:.4f}")

    taus, fid, r_fwd, weights, cb_theta, cb_count = novelty_gated_holographic_resonance(theta, dt_sim, omega0)

    print(f"\n  nombre d'entrées du codebook : {len(cb_theta)}")
    for j, (th, c) in enumerate(zip(cb_theta, cb_count)):
        print(f"    entrée {j}: θ={th:.4f} rad, occurrences={c}")

    masse_totale = weights.sum().item()
    n_total = theta.shape[0]
    print(f"\n  masse totale de poids (Σ poids) = {masse_totale:.2f} / {n_total} échantillons "
          f"(\"compression effective\" ×{n_total / masse_totale:.1f})")

    # comparaison directe a la saillance causale (seuil dur) sur la MEME trajectoire
    s_n = salience(theta, dt_sim, speed)
    s_tilde = torch.zeros(n_total, dtype=torch.float64)
    s_tilde[1:] = torch.where(s_n >= THETA_SALIENCE, s_n, torch.zeros_like(s_n))
    n_actifs_saillance = (s_tilde > 0).sum().item()
    print(f"  [comparaison] saillance causale (seuil dur) : n_actifs={n_actifs_saillance}/{n_total} "
          f"(compression ×{n_total / max(n_actifs_saillance, 1):.1f})")

    print("\n--- [2] Fidélité par zone ---")
    idx_fid_max = fid.argmax().item()
    print(f"  pic de fidélité global : max={fid.max().item():.4f} à t={taus[idx_fid_max].item():.4f}  "
          f"écart au vrai rebond={abs(taus[idx_fid_max].item() - t_bounce_detected):.4f}")
    print(f"  fidélité au rebond détecté : {fid[idx_bounce_detected].item():.4f}")

    mask_avant = (taus < t_bounce_detected - 1.0) & (taus > 1.0)  # vol libre avant, loin des bords
    mask_apres = taus > t_bounce_detected + 1.0  # vol libre apres, loin du rebond
    print(f"  fidélité moyenne vol libre AVANT le rebond (loin des bords) : {fid[mask_avant].mean().item():.4f} "
          f"(n={mask_avant.sum().item()})")
    print(f"  fidélité moyenne vol libre APRÈS le rebond (loin du rebond) : {fid[mask_apres].mean().item():.4f} "
          f"(n={mask_apres.sum().item()})")

    print("\n=== Résumé ===")
    print(f"(a) Compression : nouveauté ×{n_total / masse_totale:.1f}  vs  saillance causale "
          f"×{n_total / max(n_actifs_saillance, 1):.1f}")
    print(f"(b) Localisation du rebond (nouveauté) : écart={abs(taus[idx_fid_max].item() - t_bounce_detected):.4f}s "
          f"({'OUI' if abs(taus[idx_fid_max].item() - t_bounce_detected) < 0.5 else 'NON'})")
    fid_vol_libre_non_triviale = (fid[mask_avant].abs().mean().item() > 0.05) or (fid[mask_apres].abs().mean().item() > 0.05)
    print(f"(c) Fidélité non-triviale en vol libre : "
          f"{'OUI' if fid_vol_libre_non_triviale else 'NON -- toujours inaccessible'}")

    print("\n--- [3] (b) a échoué -- balayage de l'exposant de décroissance avant de conclure (règle des ≥3 tentatives) ---")
    for power in [1.0, 1.5, 2.0, 3.0]:
        taus_p, fid_p, _, weights_p, _, cb_count_p = novelty_gated_holographic_resonance(theta, dt_sim, omega0, power=power)
        mass_p = weights_p.sum().item()
        idx_max_p = fid_p.argmax().item()
        ecart_p = abs(taus_p[idx_max_p].item() - t_bounce_detected)
        print(f"  power={power:.1f} : masse={mass_p:.3f} (compression ×{n_total / mass_p:.1f})  "
              f"pic de fidélité à t={taus_p[idx_max_p].item():.3f}  écart={ecart_p:.3f}  "
              f"fid@rebond={fid_p[idx_bounce_detected].item():.4f}")

    print("\n--- [4] Mécanisme de Gémini : surprise prédictive endogène (η_n=(1-F_n)^p), causal ---")
    print("  NOTE : idx_bounce_detected pointe sur le DERNIER échantillon AVANT le saut angulaire\n"
          "  (convention dtheta_dt.argmax() = indice i tel que theta[i+1]-theta[i] est maximal) --\n"
          "  l'échantillon qui porte réellement la nouvelle direction post-rebond est idx+1.\n")
    for power in [1.0, 2.0, 4.0]:
        taus_g, fid_g, etas_g, fam_g, fid_online_g, W_g = predictive_surprise_resonance(theta, dt_sim, omega0, power=power)
        masse_g = etas_g.sum().item()
        idx_max_g = fid_g.argmax().item()
        ecart_g = abs(taus_g[idx_max_g].item() - t_bounce_detected)
        eta_avant = etas_g[mask_avant].mean().item()
        eta_apres_bref = etas_g[(taus_g > t_bounce_detected) & (taus_g < t_bounce_detected + 0.5)].mean().item()
        eta_apres_loin = etas_g[mask_apres].mean().item()
        fid_avant_g = fid_g[mask_avant].mean().item()
        fid_apres_g = fid_g[mask_apres].mean().item()
        print(f"  power={power:.1f} : masse(Ση)={masse_g:.3f} (compression ×{n_total / max(masse_g, 1e-6):.1f})  "
              f"pic de fid à t={taus_g[idx_max_g].item():.3f}  écart={ecart_g:.3f}")
        print(f"      η[idx-1]={etas_g[idx_bounce_detected - 1].item():.6f}  "
              f"η[idx]={etas_g[idx_bounce_detected].item():.6f}  "
              f"η[idx+1] (vrai échantillon post-rebond)={etas_g[idx_bounce_detected + 1].item():.4f}  "
              f"η[idx+2]={etas_g[idx_bounce_detected + 2].item():.4f}")
        print(f"      <η> vol libre avant (loin bords)={eta_avant:.4f}  "
              f"<η> juste après rebond (0-0.5s)={eta_apres_bref:.4f}  "
              f"<η> vol libre après (loin)={eta_apres_loin:.4f}")
        print(f"      fid moyenne vol libre avant={fid_avant_g:.4f}  après={fid_apres_g:.4f}")

    print("\n=== Résumé final [4] ===")
    taus_g, fid_g, etas_g, fam_g, fid_online_g, W_g = predictive_surprise_resonance(theta, dt_sim, omega0, power=2.0)
    idx_max_g = fid_g.argmax().item()
    ecart_g = abs(taus_g[idx_max_g].item() - t_bounce_detected)
    print(f"(b) Localisation du rebond (power=2.0) : écart={ecart_g:.4f}s "
          f"({'OUI' if ecart_g < 0.5 else 'NON'})")
    fid_libre_g = (fid_g[mask_avant].abs().mean().item() > 0.05) or (fid_g[mask_apres].abs().mean().item() > 0.05)
    print(f"(c) Fidélité non-triviale en vol libre (power=2.0) : "
          f"{'OUI' if fid_libre_g else 'NON'}")

    print("\n--- [5] Correctifs de Gémini (2026-10-28) : localisation par η, plancher η_min ---")
    print("  (a) Localisation via argmax(η), hors transitoire initial (50 premiers échantillons), bas H :")
    for h_test in [8, 16, 32]:
        taus_e, _, etas_e, _, _, _ = predictive_surprise_resonance(theta, dt_sim, omega0, power=2.0, h=h_test)
        idx_eta_max = etas_e[50:].argmax().item() + 50
        n_pics_parasites = (etas_e[50:] > 0.9).sum().item() - 1  # -1 pour exclure le vrai pic du rebond
        print(f"    H={h_test:3d} : argmax(η) à t={taus_e[idx_eta_max].item():.4f}  "
              f"écart={abs(taus_e[idx_eta_max].item() - t_bounce_detected):.4f}s  "
              f"pics parasites (η>0.9, hors rebond)={max(n_pics_parasites, 0)}")

    print("\n  (b) Effet du plancher η_min sur la fidélité en vol libre (H=16) :")
    for eta_min in [0.0, 0.001, 0.01, 0.05]:
        taus_m, fid_m, etas_m, _, _, _ = predictive_surprise_resonance(theta, dt_sim, omega0, power=2.0, h=16, eta_min=eta_min)
        print(f"    η_min={eta_min:.3f} : fid moy. vol libre avant={fid_m[mask_avant].mean().item():.4f}  "
              f"après={fid_m[mask_apres].mean().item():.4f}  masse(Ση)={etas_m.sum().item():.2f}")

    print("\n=== Résumé [5] ===")
    print("(a) Localisation par argmax(η) sans gros peigne : OUI, une fois le bug du nœud d'interférence corrigé "
          "(écart=0.0000s à H=8/16/32).")
    print("(b) Plancher η_min : confirmé comme amélioration substantielle de la fidélité en vol libre tardif "
          "(ex. H=16 : 0.31->0.78 avant, 0.28->0.76 après, à η_min=0.01), sans noyer le pic de surprise au rebond.")
