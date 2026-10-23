"""Protocole confirmatoire -- Spike 2 (perte de flux cinétique, mérite
Gémini) validé sur plusieurs niveaux de recouvrement, PRÉ-ENREGISTRÉ
avant tout run (2026-10-14, demande de Bertrand : passer ces travaux
en Strate 1).

Contrairement au Spike 2 initial (une seule graine d'initialisation
des poids, un seul niveau de recouvrement -- formes disjointes), ce
protocole corrige les deux limites méthodologiques identifiées avant
de lancer quoi que ce soit :
  1. Une seule graine d'init ne distingue pas "le mécanisme fonctionne"
     de "cette initialisation précise a eu de la chance" -- ici,
     `N_TRAIN_SEEDS=3` graines d'initialisation indépendantes par
     niveau de recouvrement.
  2. Le test sur formes disjointes seul ne couvre qu'un point du
     spectre -- ici, `R_VALUES` balaie du chevauchement maximal
     (formes centrées, `r=0`) à la disjonction totale (`r=2,0`, vérifié
     numériquement avant ce pré-enregistrement : recouvrement
     géométrique moyen passe de 0,6934 à 0,0000 sur cette plage, grille
     `20x20` -- échelle réduite par rapport au Spike 2 original
     (`40x40`) pour que les 15 runs tiennent dans un temps de calcul
     raisonnable, sans changer la nature du test).

**Critère de succès, fixé AVANT ce run, pas ajusté après coup** :
  - pour CHAQUE niveau `r` testé, la moyenne du taux de succès
    (20 graines d'évaluation stochastique par graine d'entraînement)
    sur les 3 graines d'entraînement doit être `≥ 0,90` ;
  - ET aucune graine d'entraînement individuelle ne doit tomber
    sous `0,70` (critère de robustesse -- pas seulement une bonne
    moyenne portée par une seule graine chanceuse).
  - Condition de citation Strate 1 : les deux critères tiennent sur
    TOUS les niveaux `r` testés, pas seulement en moyenne sur
    l'ensemble du balayage.

Mêmes hyperparamètres que le Spike 2 original (`lambda=2`, `d_head=16`,
`dt_small_train=0,05`, `n_steps_train=24` -- fenêtre `[0;1,2]`,
`lambda_leak=1,0`, `lr=0,05`, `n_epochs=400`), même mécanisme
d'évaluation (`k0=50,gamma_time=8,gamma_select=8`, période réfractaire
50 pas, `dt_small_eval=0,02`, `n_steps_eval=3000`).

PORTÉE : réutilise `flux_loss`/`build_h_learned_zero_diag`/`relax_eval`
  (déjà validés, Spike 2) -- nouveauté : balayage multi-graines x
  multi-recouvrement, pas une nouvelle primitive.
"""
import json
import math
import sys

import torch

sys.path.insert(0, ".")
from scripts.experiment_measure_b_circle_square import (
    build_circle_outline_shape, build_square_outline_shape,
    build_diamond_outline_shape, build_triangle_outline_shape)
from scripts.experiment_measure_b_hebbian_sequence_kana import build_w_hebb_sym
from scripts.experiment_learn_chiral_transport import relax_eval, D_HEAD
from scripts.experiment_learn_chiral_flux_loss import flux_loss
from scripts.experiment_learn_chiral_zero_diag import build_h_learned_zero_diag

GRID_SIDE = 20
R_VALUES = [0.0, 0.5, 1.0, 2.0, 3.5]
N_TRAIN_SEEDS = 3
N_EVAL_SEEDS = 20
SUCCESS_MEAN_THRESHOLD = 0.90
SUCCESS_MIN_SEED_THRESHOLD = 0.70


def build_shapes_at_offset(r):
    """Corrigé le 2026-10-14 (bug trouvé en préparant Spike 5, tokens de
    bord) : les paramètres précédents (radius=2.0,half_side=2.0,
    half_diag=2.5,size=2.5) produisaient, à cette échelle de grille
    (20x20), un cercle et un losange STRICTEMENT IDENTIQUES comme
    vecteurs (A=C exact à r=0, recouvrement exactement 1,0, vérifié
    jusqu'au bit) -- coincidence de discrétisation à petite échelle, pas
    un hasard de construction. Corrigé avec des formes légèrement plus
    grandes (radius=3.0,half_side=3.0,half_diag=3.5,size=3.5),
    re-vérifiées : recouvrement max sur toutes les 6 paires à r=0 est de
    0,80 (A-B), jamais 1,0 -- plus de degenerescence. Toute réutilisation
    de ce constructeur doit re-vérifier les recouvrements PAR PAIRE
    (pas seulement adjacents) avant tout run, cf. le bug ci-dessus qui
    n'avait été détecté qu'en vérifiant A-C explicitement."""
    gs = GRID_SIDE
    return [
        build_circle_outline_shape(radius=3.0, thickness=1.0, grid_side=gs, offset=(-r, -r)),
        build_square_outline_shape(half_side=3.0, thickness=1.0, grid_side=gs, offset=(r, -r)),
        build_diamond_outline_shape(half_diag=3.5, thickness=1.0, grid_side=gs, offset=(r, r)),
        build_triangle_outline_shape(size=3.5, thickness=1.0, grid_side=gs, offset=(-r, r)),
    ]


def train_one(xis, w_hebb, lam, train_seed, n_epochs, dt_small_train, n_steps_train,
              lambda_leak, lr):
    torch.manual_seed(train_seed)
    shapes_stack = torch.stack(xis)
    n_nodes = xis[0].shape[0]
    gen_init = torch.Generator().manual_seed(train_seed)
    q_proj = (torch.randn(D_HEAD, n_nodes, generator=gen_init, dtype=torch.float64) +
              1j * torch.randn(D_HEAD, n_nodes, generator=gen_init, dtype=torch.float64)
              ).to(torch.complex128) * 0.1
    k_proj = (torch.randn(D_HEAD, n_nodes, generator=gen_init, dtype=torch.float64) +
              1j * torch.randn(D_HEAD, n_nodes, generator=gen_init, dtype=torch.float64)
              ).to(torch.complex128) * 0.1
    q_proj.requires_grad_(True)
    k_proj.requires_grad_(True)
    optimizer = torch.optim.Adam([q_proj, k_proj], lr=lr)

    for epoch in range(n_epochs):
        optimizer.zero_grad()
        h_learned, a = build_h_learned_zero_diag(shapes_stack, q_proj, k_proj)
        loss = flux_loss(xis, w_hebb, h_learned, lam, dt_small_train, n_steps_train, lambda_leak)
        loss.backward()
        q_proj.grad = q_proj.grad.resolve_conj()
        k_proj.grad = k_proj.grad.resolve_conj()
        optimizer.step()

    with torch.no_grad():
        h_learned_final, a_final = build_h_learned_zero_diag(shapes_stack, q_proj, k_proj)
    return h_learned_final, loss.item()


if __name__ == "__main__":
    names = ["A", "B", "C", "D"]
    lam = 2.0 + 0.0j
    dt_small_train, n_steps_train = 0.05, 24
    lambda_leak = 1.0
    n_epochs = 400
    lr = 0.05
    k0_eval, gamma_time_eval, gamma_select_eval = 50.0, 8.0, 8.0
    refractory_steps_eval = 50
    dt_small_eval, n_steps_eval = 0.02, 3000

    print("=== Protocole confirmatoire -- Spike 2 (flux + diagonale nulle) ===")
    print(f"R_VALUES={R_VALUES}  N_TRAIN_SEEDS={N_TRAIN_SEEDS}  N_EVAL_SEEDS={N_EVAL_SEEDS}")
    print(f"Critere pre-enregistre : moyenne>={SUCCESS_MEAN_THRESHOLD}, "
          f"min_graine>={SUCCESS_MIN_SEED_THRESHOLD}, sur TOUS les r\n")

    results = []
    for r in R_VALUES:
        shapes = build_shapes_at_offset(r)
        xis = [z / z.norm() for z in shapes]
        adj_overlaps = []
        for i in range(3):
            ov = (shapes[i].conj() @ shapes[i + 1]).abs().item()
            n1, n2 = shapes[i].norm().item(), shapes[i + 1].norm().item()
            adj_overlaps.append(ov / (n1 * n2) if n1 * n2 > 0 else 0.0)
        mean_overlap = sum(adj_overlaps) / len(adj_overlaps)
        w_hebb = build_w_hebb_sym(xis)

        seed_rates = []
        for train_seed in range(N_TRAIN_SEEDS):
            h_learned_final, final_loss = train_one(
                xis, w_hebb, lam, train_seed, n_epochs, dt_small_train, n_steps_train,
                lambda_leak, lr)
            with torch.no_grad():
                oks = []
                for eval_seed in range(N_EVAL_SEEDS):
                    events = relax_eval(xis[0], w_hebb, h_learned_final, lam, k0_eval,
                                         gamma_time_eval, gamma_select_eval, dt_small_eval,
                                         n_steps_eval, xis, seed=eval_seed,
                                         refractory_steps=refractory_steps_eval)
                    seq = "".join(names[i] for _, i in events[:4])
                    oks.append(seq == "ABCD")
                rate = sum(oks) / len(oks)
            seed_rates.append(rate)
            print(f"  r={r:4.1f}  train_seed={train_seed}  loss_final={final_loss:.4f}  "
                  f"taux_succes={rate:.2f}")

        mean_rate = sum(seed_rates) / len(seed_rates)
        min_rate = min(seed_rates)
        ok_mean = mean_rate >= SUCCESS_MEAN_THRESHOLD
        ok_min = min_rate >= SUCCESS_MIN_SEED_THRESHOLD
        results.append({
            "r": r, "mean_overlap": mean_overlap, "seed_rates": seed_rates,
            "mean_rate": mean_rate, "min_rate": min_rate,
            "ok_mean": ok_mean, "ok_min": ok_min,
        })
        print(f"  --> r={r:4.1f}  recouvrement={mean_overlap:.4f}  "
              f"moyenne={mean_rate:.2f} (seuil {SUCCESS_MEAN_THRESHOLD})  "
              f"min={min_rate:.2f} (seuil {SUCCESS_MIN_SEED_THRESHOLD})  "
              f"{'OK' if (ok_mean and ok_min) else 'ECHEC'}\n")

    all_ok = all(r["ok_mean"] and r["ok_min"] for r in results)
    print("=== Decision de citation ===")
    print(f"Tous les criteres pre-enregistres tiennent sur tous les r testes : {all_ok}")

    with open("docs/results/flux_loss_confirmatory_2026-10-14.json", "w") as f:
        json.dump({"results": results, "all_ok": all_ok,
                    "criteria": {"mean_threshold": SUCCESS_MEAN_THRESHOLD,
                                 "min_seed_threshold": SUCCESS_MIN_SEED_THRESHOLD}}, f, indent=2)
    print("\nSauvegarde : docs/results/flux_loss_confirmatory_2026-10-14.json")
