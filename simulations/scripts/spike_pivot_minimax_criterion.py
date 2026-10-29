"""Spike -- hermitian : critère minimax causal de sélection du pivot
(2026-10-29), suite directe de `spike_two_segment_oracle_v2.py`.

Ce dernier a établi (RESULTAT 1/8, correctifs Gémini appliqués) que le choix
du rebond-pivot domine le gain bien plus que H, et a explicitement laissé
ouverte la question d'un critère de sélection fondé sur la portée de la
segmentation plutôt qu'un argmax(η) aveugle. Gémini propose maintenant ce
critère : au lieu de choisir le pivot de surprise maximale, pondérer chaque
candidat par l'asymétrie de la coupe qu'il produit --

    P_k = η_k / max(t_k - t0, t_cible - t_k)                          (1, "simple")
    P_k = η_k · exp(-(t_k - t_médian)² / (2σ_τ²)), t_médian=(t0+t_cible)/2  (2, "exponentiel")

(2) est la forme réellement motivée par l'argument physique de Gémini
(l'erreur de prédiction diverge en e^{λτ}, dominée par le plus long des deux
segments) -- (1) est présentée par Gémini elle-même comme "plus simplement",
une SIMPLIFICATION, pas une reformulation équivalente. Pénaliser l'asymétrie
linéairement (1) ou en gaussienne centrée (2) sont deux paris de forme
différents, pas la même fonction sous deux écritures -- à vérifier, pas à
accepter tel quel.

HYPOTHÈSE (avant tout calcul) : P_k (une des deux formes, ou les deux)
classe le 1er rebond au-dessus du 2e sur CHAQUE H où le gain empirique (déjà
mesuré dans spike_two_segment_oracle_v2.py, RESULTAT 1/8) favorise le 1er
rebond, et inversement pour H=256 (seul cas où le 2e rebond gagne
empiriquement, de peu : gain 1,20 contre 1,09).

L'hypothèse est fausse si : P_k classe dans le mauvais ordre pour au moins
un H parmi les 4 déjà mesurés -- sur CETTE trajectoire précise, les deux
candidats (t≈5,27 et t≈28,19) sont loin d'être centrés sur [0,35]
(t_médian=17,5) : le 1er rebond est proche de t0, le 2e est proche de
t_cible, les deux segments max(τ_amont,τ_aval) qu'ils produisent sont
proches en valeur (29,73 vs 28,19) -- un terrain qui ne favorise clairement
aucun des deux par la seule pénalité d'asymétrie, donc un test sévère pour
le critère (il doit se reposer sur le rapport des η_k, pas sur l'asymétrie
seule, pour trancher correctement).

Ne relance PAS les simulations physiques (backward/forward) -- réutilise
uniquement les η déjà calculables depuis M (lecture directe), comparés aux
résultats empiriques (gain) déjà archivés dans le docstring RESULTAT de
spike_two_segment_oracle_v2.py. Protocole minimal, conforme à la règle
spike (preuve la plus petite possible).

RESULTAT (2026-10-29) : NON -- hypothèse infirmée sur cette trajectoire.

  H     η_1     η_2   P_lin_1  P_lin_2  P_exp_1  P_exp_2  meilleur_réel  lin  exp
  64  0,2088  0,2905  0,00702  0,01031  0,07865  0,13772       1        NON  NON
 128  0,2021  0,2609  0,00680  0,00925  0,07609  0,12367       1        NON  NON
 256  0,1955  0,1691  0,00658  0,00600  0,07362  0,08014       2        NON  OUI
 512  0,1906  0,1017  0,00641  0,00361  0,07176  0,04819       1        OUI  OUI

  Accord avec le meilleur pivot empirique réel : P_lin 1/4 -- P_exp 2/4.

  Cause identifiée (pas un échec inexpliqué) : sur cette trajectoire,
  t1=5,271 et t2=28,191 sont quasi SYMÉTRIQUES par rapport à t_médian=17,5
  (écarts 12,23 et 10,69) -- exactement le terrain annoncé par l'hypothèse
  comme un test sévère. Les deux pénalités d'asymétrie (linéaire :
  max(τ_amont,τ_aval)=29,73 vs 28,19 ; gaussienne : exp(-0,985) vs
  exp(-0,746)) sont donc TROP PROCHES pour contrebalancer l'écart de η_k
  lui-même -- P_k ∝ η_k à un facteur presque constant près sur ce cas,
  pour les deux formes. Le classement de P_k suit donc presque exactement
  le classement de η_k seul, qui anti-corrèle avec le gain empirique à
  H=64 et H=128 (η_2>η_1 mais pivot 1 empiriquement bien meilleur -- cf.
  spike_two_segment_oracle_v2.py, gain 1,26 contre 0,45). Le critère
  minimax, sur ce terrain, n'apporte donc quasiment aucune correction par
  rapport à l'argmax(η) aveugle qu'il devait remplacer.

  Forme exponentielle (2) légèrement meilleure que la forme linéaire (1)
  simplifiée (2/4 contre 1/4) -- cohérent avec la réserve posée avant le
  run (la simplification "plus simplement" proposée par Gémini n'est pas
  neutre, elle affaiblit le signal recherché), mais ni l'une ni l'autre
  n'est validée : 2/4 n'est pas mieux que le hasard sur un choix binaire.

DECISION : l'hypothèse est INFIRMÉE sur cette trajectoire précise, pour
  les deux formes de P_k. Ce n'est PAS une réfutation du principe
  minimax lui-même (l'argument physique -- l'erreur dominée par le plus
  long segment -- reste correct) : c'est la démonstration que, sur CE
  terrain (deux candidats presque symétriques par rapport à t_médian),
  la pénalité d'asymétrie est trop faible pour corriger un η_k
  trompeur -- le vrai problème diagnostiqué dans spike_two_segment_
  oracle_v2.py n'était pas l'asymétrie temporelle des segments, mais le
  fait que η_k (surprise locale au pivot) ne prédit pas fiablement
  l'erreur de RÉTRODICTION qui en résultera. Piste restante, non
  testée ici : remplacer η_k par un proxy construit directement sur la
  longueur du segment amont résultant (ex. τ_amont lui-même, sans
  pondération par η) -- revient à ignorer la surprise locale et choisir
  purement par portée, l'hypothèse opposée à celle testée ici, jamais
  encore essayée.
"""
import math
import sys

import torch

sys.path.insert(0, ".")
from scripts.experiment_sinai_billiard_physics import simulate_sinai_trajectory
from scripts.spike_holographic_resonance import build_direction_signal
from scripts.spike_spatiotemporal_pivot import build_spatiotemporal_pivot

BOX_HALF, DISK_RADIUS, SPEED, DT_SIM = 10.0, 3.0, 1.0, 0.001

# classement empirique réel, archivé dans spike_two_segment_oracle_v2.py
# (RESULTAT 1/8) -- gain = err_direct / err_amont, plus haut = meilleur pivot
GAIN_EMPIRIQUE = {
    64:  {1: 1.26, 2: 0.45},
    128: {1: 1.10, 2: 0.53},
    256: {1: 1.09, 2: 1.20},
    512: {1: 2.10, 2: 0.44},
}
MEILLEUR_PIVOT_EMPIRIQUE = {
    H: max(g, key=g.get) for H, g in GAIN_EMPIRIQUE.items()
}


if __name__ == "__main__":
    print("=== Spike -- critère minimax causal de sélection du pivot ===\n")

    x0, y0, theta0 = -8.0, 0.3, 0.15
    vx0, vy0 = SPEED * math.cos(theta0), SPEED * math.sin(theta0)
    t0, t_cible = 0.0, 35.0
    record_every = 10

    ts, xs, ys, bounces = simulate_sinai_trajectory(x0, y0, vx0, vy0, t_cible, BOX_HALF, DISK_RADIUS,
                                                      dt=DT_SIM, record_every=record_every)
    assert bounces == 2, f"attendu 2 rebonds reels, obtenu {bounces}"
    theta = build_direction_signal(xs, ys, record_every * DT_SIM)
    xs_t, ys_t = xs[:-1], ys[:-1]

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
    assert len(t_bounces_real) == 2
    print(f"rebonds détectés : t1={t_bounces_real[0]:.3f}  t2={t_bounces_real[1]:.3f}")
    print(f"t0={t0}  t_cible={t_cible}  t_médian={(t0 + t_cible) / 2:.3f}\n")

    omega0 = 2 * math.pi * SPEED / (2 * BOX_HALF)
    t_median = (t0 + t_cible) / 2
    # sigma_tau : pas pré-enregistré par Gémini -- choix le plus neutre
    # disponible, un quart de la fenêtre totale (valeur usuelle pour une
    # gaussienne couvrant raisonnablement tout [t0, t_cible])
    sigma_tau = (t_cible - t0) / 4

    print(f"{'H':>5} {'eta_1':>8} {'eta_2':>8} {'P_lin_1':>9} {'P_lin_2':>9} "
          f"{'P_exp_1':>9} {'P_exp_2':>9} {'meilleur_empirique':>19} "
          f"{'lin_accord':>10} {'exp_accord':>10}")
    n_accord_lin, n_accord_exp, n_total = 0, 0, 0
    for H in [64, 128, 256, 512]:
        M, etas, taus, omega_matrix, x_phys, y_phys = build_spatiotemporal_pivot(
            xs_t, ys_t, theta, record_every * DT_SIM, omega0, power=2.0, h=H, eta_min=0.01)

        eta_k = {}
        for num_rebond, tb in enumerate(t_bounces_real, start=1):
            fenetre = (taus - tb).abs() < 0.5
            eta_k[num_rebond] = etas[fenetre].max().item() if fenetre.any() else 0.0

        P_lin, P_exp = {}, {}
        for num_rebond, tb in enumerate(t_bounces_real, start=1):
            tb_f = float(tb)
            denom = max(tb_f - t0, t_cible - tb_f)
            P_lin[num_rebond] = eta_k[num_rebond] / denom
            P_exp[num_rebond] = eta_k[num_rebond] * math.exp(-((tb_f - t_median) ** 2) / (2 * sigma_tau ** 2))

        meilleur_lin = max(P_lin, key=P_lin.get)
        meilleur_exp = max(P_exp, key=P_exp.get)
        meilleur_reel = MEILLEUR_PIVOT_EMPIRIQUE[H]

        accord_lin = meilleur_lin == meilleur_reel
        accord_exp = meilleur_exp == meilleur_reel
        n_accord_lin += int(accord_lin)
        n_accord_exp += int(accord_exp)
        n_total += 1

        print(f"{H:5d} {eta_k[1]:8.4f} {eta_k[2]:8.4f} {P_lin[1]:9.5f} {P_lin[2]:9.5f} "
              f"{P_exp[1]:9.5f} {P_exp[2]:9.5f} {meilleur_reel:19d} "
              f"{'OUI' if accord_lin else 'NON':>10} {'OUI' if accord_exp else 'NON':>10}")

    print(f"\nAccord avec le meilleur pivot empirique réel : "
          f"P_lin {n_accord_lin}/{n_total} -- P_exp {n_accord_exp}/{n_total}")
