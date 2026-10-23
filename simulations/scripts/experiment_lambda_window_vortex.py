"""Plan multi-dimensionnel de séparabilité -- Axe 2 : amortissement
`λ=‖I‖/‖R‖` (2026-10-15).

Reformulation de Gémini (fenêtre dynamique `[λ_min,λ_max]` où le flux
chiral compense exactement la dissipation hebbienne -- en-dessous,
relaxation pure sans enchaînement ; au-dessus, rotation balistique sans
collapse net), appliquée ICI sur l'opérateur APPRIS (`H_learned`,
Axe 1 -- modes de vortex, succès 1,00/1,00/1,00), pas sur `W_seq`
construit à la main (déjà balayé le 2026-10-11,
`experiment_measure_b_lambda_kana_scan.py` -- pas une redite).

Protocole : `H_learned` entraîné UNE SEULE FOIS (`λ=2`, référence déjà
validée), puis réévalué SANS réentraînement à plusieurs valeurs de
`λ` -- teste la robustesse dynamique d'un opérateur donné, pas un
nouvel apprentissage à chaque point.

Mesure complémentaire bon marché : spectre complexe du générateur
`G=-I+W_hebb+λ·H_learned` (la dynamique est `ż=G·z`) -- `H_learned` est
ANTI-hermitien par construction (`A=S-S†`), donc `M=W_hebb+λH_learned`
n'est hermitien que pour `λ=0` : vérifier si le spectre de `G` s'étale
symétriquement (`Re(ω)` distribué autour de `-1`) ou s'accumule vers
des points exceptionnels (non-hermiticité, "effet de peau").

PORTÉE : réutilise `build_vortex_tokens`/`train_one`/`relax_eval`
  (Axe 1, déjà validés) -- nouveauté : balayage de `λ` à poids figés +
  diagnostic spectral.
"""
import sys

import torch

sys.path.insert(0, ".")
from scripts.experiment_vortex_phase_separability import build_vortex_tokens, train_one
from scripts.experiment_measure_b_hebbian_sequence_kana import build_w_hebb_sym
from scripts.experiment_learn_chiral_transport import relax_eval

LAMBDA_VALUES = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]


if __name__ == "__main__":
    names = ["A", "B", "C", "D"]
    lam_train = 2.0 + 0.0j
    dt_small_train, n_steps_train = 0.05, 24
    n_epochs = 400
    lr = 0.05
    k0_eval, gamma_time_eval, gamma_select_eval = 50.0, 8.0, 8.0
    refractory_steps_eval = 50
    dt_small_eval, n_steps_eval = 0.02, 3000
    n_eval_seeds = 20

    print("=== Axe 2 -- fenetre d'amortissement lambda=||I||/||R|| (H_learned fixe) ===\n")

    xis = build_vortex_tokens([0, 1, 2, 3])
    w_hebb = build_w_hebb_sym(xis)
    h_learned, a_final, losses = train_one(
        xis, w_hebb, lam_train, 0, n_epochs, dt_small_train, n_steps_train, lr)
    print(f"H_learned entraine une seule fois (lambda={lam_train}), perte finale={losses[-1]:.4f}\n")

    norm_r = w_hebb.norm().item()
    norm_i = h_learned.norm().item()
    print(f"||W_hebb||_F={norm_r:.4f}  ||H_learned||_F={norm_i:.4f}  "
          f"ratio natif (a lambda=1)={norm_i/norm_r:.4f}\n")

    identity = torch.eye(xis[0].shape[0], dtype=torch.complex128)

    for lam_val in LAMBDA_VALUES:
        lam = complex(lam_val, 0.0)
        generator = -identity + w_hebb + lam_val * h_learned
        eigvals = torch.linalg.eigvals(generator)
        re_parts = eigvals.real
        max_re = re_parts.max().item()
        min_re = re_parts.min().item()
        spread = re_parts.std().item()

        oks = []
        timeouts = 0
        for seed in range(n_eval_seeds):
            events = relax_eval(xis[0], w_hebb, h_learned, lam, k0_eval, gamma_time_eval,
                                 gamma_select_eval, dt_small_eval, n_steps_eval, xis,
                                 seed=seed, refractory_steps=refractory_steps_eval)
            seq = "".join(names[i] for _, i in events[:4])
            oks.append(seq == "ABCD")
            if len(events) < 4:
                timeouts += 1
        rate = sum(oks) / len(oks)
        print(f"  lambda={lam_val:5.1f}  taux_ABCD={rate:.2f}  timeout={timeouts}/{n_eval_seeds}  "
              f"Re(omega) min/max/std={min_re:.3f}/{max_re:.3f}/{spread:.3f}  "
              f"ratio_effectif={lam_val*norm_i/norm_r:.3f}")

    print("\nReference deja etablie : lambda=2.0 (entrainement), taux_ABCD=1.00 (Axe 1)")
