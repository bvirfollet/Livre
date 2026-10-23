"""Gating par HORLOGE EXTERNE -- fréquence de resynchronisation apprise
(2026-10-16, demande de Bertrand : reprendre le principe de "Palier 1"
du 2026-10-13, l'horloge périodique externe, indépendante des
événements, qui avait restauré l'exploration en Expérience B --
appliqué ici au gating de la chaîne A→B→C→D).

Différence fondamentale avec le gating différentiable testé
aujourd'hui (`experiment_learned_gating.py`, échec par
sous-différenciation -- la porte se figeait en mélange flou) : ici la
porte ne dépend JAMAIS de l'état `z(t)`, seulement du TEMPS ÉCOULÉ
depuis le début de la transition en cours -- un générateur EXTERNE au
système dynamique lui-même, comme une horloge de métronome plutôt
qu'un détecteur d'état.

  gate_k(t) = softmax_k(β_temps·cos(2π(t/T - k/3)))

`T` (période de la "mesure" complète, les 3 étages) et `β_temps`
(acuité du passage d'un étage à l'autre) sont les seuls paramètres
appris -- plus `c_k` (coefficients complexes par étage, comme avant).
Hypothèse testée : si le temps de transit naturel A→B→C→D est
relativement stable (déjà mesuré empiriquement sur ce système, cf.
2026-10-11), une horloge EXTERNE correctement synchronisée pourrait
reproduire l'effet du switch manuel sans jamais avoir besoin de
"regarder" l'état -- à la manière d'une mesure musicale qui bat le
tempo sans écouter les notes.

PORTÉE : réutilise `h_active`-like structure/`relax_eval`-like
  mécanisme (déjà validés) -- nouveauté : porte fonction du temps
  écoulé, pas de l'état.
"""
import math
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
from scripts.experiment_learn_chiral_flux_loss_confirmatory import build_shapes_at_offset
from scripts.experiment_measure_b_hebbian_sequence_kana import build_w_hebb_sym

BETA_LOSS = 20.0


def clock_gate_weights(t_elapsed, period, beta_time):
    phase = 2.0 * math.pi * (t_elapsed / period - torch.arange(3, dtype=torch.float64) / 3.0)
    return torch.softmax(beta_time * torch.cos(phase), dim=0)


def h_active_clock_z(t_elapsed, w_stages_z, period, beta_time, c_k):
    """Variante efficace -- combine les 3 produits matrice-vecteur DEJA
    calcules (w_stages_z[k]=w_stages[k]@z, couteux O(N^2), fait une
    seule fois par appelant) par les poids scalaires, au lieu de
    reconstruire la matrice N×N complete a chaque pas (corrige le
    probleme de performance du premier essai -- 822 min CPU, bloque
    avant terminaison, cf. DevPlan)."""
    g = clock_gate_weights(t_elapsed, period, beta_time)
    out = g[0] * c_k[0] * w_stages_z[0]
    out = out + g[1] * c_k[1] * w_stages_z[1]
    out = out + g[2] * c_k[2] * w_stages_z[2]
    return out


def contrastive_loss_clock(xis, w_hebb, w_stages, lam, period, beta_time, c_k, beta_loss,
                            dt_small, n_steps):
    n = len(xis)
    xis_stack = torch.stack(xis)
    total_loss = 0.0
    for depart_idx in range(n - 1):
        cible_idx = depart_idx + 1
        z = xis[depart_idx].clone()
        t_elapsed = torch.tensor(0.0, dtype=torch.float64)
        for _ in range(n_steps):
            w_stages_z = [w @ z for w in w_stages]
            h_term = h_active_clock_z(t_elapsed, w_stages_z, period, beta_time, c_k)
            z_dot = -z + (w_hebb @ z) + lam * h_term
            scores = (xis_stack.conj() @ z_dot).real
            log_probs = F.log_softmax(beta_loss * scores, dim=0)
            total_loss = total_loss - log_probs[cible_idx]
            z = z + dt_small * z_dot
            t_elapsed = t_elapsed + dt_small
    return total_loss / ((n - 1) * n_steps)


def train_clock(xis, w_hebb, w_stages, lam, train_seed, n_epochs, dt_small_train, n_steps_train,
                 lr, period_init, beta_loss=BETA_LOSS, max_grad_norm=1.0):
    torch.manual_seed(train_seed)
    gen = torch.Generator().manual_seed(train_seed)
    log_period = torch.tensor(math.log(period_init), dtype=torch.float64, requires_grad=True)
    beta_time = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    c_k_real = (torch.ones(3, dtype=torch.float64) +
                torch.randn(3, generator=gen, dtype=torch.float64) * 0.05).requires_grad_(True)
    c_k_imag = (torch.randn(3, generator=gen, dtype=torch.float64) * 0.05).requires_grad_(True)

    optimizer = torch.optim.Adam([log_period, beta_time, c_k_real, c_k_imag], lr=lr)

    losses = []
    for epoch in range(n_epochs):
        optimizer.zero_grad()
        period = log_period.exp()
        c_k = (c_k_real + 1j * c_k_imag).to(torch.complex128)
        loss = contrastive_loss_clock(xis, w_hebb, w_stages, lam, period, beta_time, c_k,
                                       beta_loss, dt_small_train, n_steps_train)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([log_period, beta_time, c_k_real, c_k_imag],
                                        max_norm=max_grad_norm)
        optimizer.step()
        losses.append(loss.item())

    with torch.no_grad():
        period_final = log_period.exp().detach()
        c_k_final = (c_k_real + 1j * c_k_imag).to(torch.complex128)
    return period_final, beta_time.detach(), c_k_final, losses


def relax_eval_clock(z0, w_hebb, w_stages, lam, period, beta_time, c_k, k0, gamma_time,
                      gamma_select, dt_small, n_steps, xis, seed, refractory_steps):
    gen = torch.Generator().manual_seed(seed)
    z = z0.clone()
    events = []
    steps_since_collapse = refractory_steps
    t_elapsed = torch.tensor(0.0, dtype=torch.float64)
    for step in range(n_steps):
        w_stages_z = [w @ z for w in w_stages]
        h_term = h_active_clock_z(t_elapsed, w_stages_z, period, beta_time, c_k)
        z_dot = -z + (w_hebb @ z) + lam * h_term
        z = z + dt_small * z_dot
        t_elapsed = t_elapsed + dt_small
        steps_since_collapse += 1
        if (step + 1) % 10 == 0 and z.norm().item() > 1e4:
            z = z / z.norm()
        overlaps_sq = torch.stack([(xi.conj() @ (z / z.norm())).abs() ** 2 for xi in xis])
        p_max = overlaps_sq.max().item()
        if steps_since_collapse > refractory_steps:
            rate = k0 * (p_max ** gamma_time)
            p_jump = 1.0 - math.exp(-rate * dt_small) if rate > 0 else 0.0
            if p_jump > 0 and torch.rand((), generator=gen).item() < p_jump:
                sharp = overlaps_sq.clamp(min=1e-12) ** gamma_select
                probs = sharp / sharp.sum()
                drawn_idx = torch.multinomial(probs, 1, generator=gen).item()
                events.append((step * dt_small, drawn_idx))
                z = xis[drawn_idx].clone()
                steps_since_collapse = 0
                t_elapsed = torch.tensor(0.0, dtype=torch.float64)  # horloge resynchronisee au collapse
    return events


if __name__ == "__main__":
    names = ["A", "B", "C", "D"]
    lam = 2.0 + 0.0j
    dt_small_train, n_steps_train = 0.05, 24
    n_epochs = 400
    lr = 0.02
    k0_eval, gamma_time_eval, gamma_select_eval = 50.0, 8.0, 8.0
    refractory_steps_eval = 50
    dt_small_eval, n_steps_eval = 0.02, 3000
    n_eval_seeds = 20
    n_train_seeds = 5
    PERIOD_INIT_VALUES = [0.6, 1.2, 2.4]  # fenetre d'entrainement = 1.2 (3x0.4 par etage)

    shapes = build_shapes_at_offset(0.0)
    xis = [z / z.norm() for z in shapes]
    w_hebb = build_w_hebb_sym(xis)
    w_stages = [torch.outer(xis[k + 1], xis[k].conj()) for k in range(3)]

    print("=== Gating par horloge externe -- cas r=0 ===\n")

    for period_init in PERIOD_INIT_VALUES:
        print(f"--- period_init={period_init} ---")
        for train_seed in range(n_train_seeds):
            period, beta_time, c_k, losses = train_clock(
                xis, w_hebb, w_stages, lam, train_seed, n_epochs, dt_small_train, n_steps_train,
                lr, period_init)
            oks = []
            for eval_seed in range(n_eval_seeds):
                events = relax_eval_clock(xis[0], w_hebb, w_stages, lam, period, beta_time, c_k,
                                           k0_eval, gamma_time_eval, gamma_select_eval,
                                           dt_small_eval, n_steps_eval, xis, seed=eval_seed,
                                           refractory_steps=refractory_steps_eval)
                seq = "".join(names[i] for _, i in events[:4])
                oks.append(seq == "ABCD")
            rate = sum(oks) / len(oks)
            print(f"  train_seed={train_seed}  loss_finale={losses[-1]:.4f}  taux_ABCD={rate:.2f}  "
                  f"period_final={period.item():.3f}  beta_time={beta_time.item():.3f}")
        print()

    print("References deja etablies (r=0) :")
    print("  gating manuel (switch discret externe)  : taux=1.00")
    print("  gating differentiable sur z(t)           : taux=0.00 (porte figee en melange flou)")
