"""Transport chiral (référence à la main + apprentissage QK†) sur des
formes SANS AUCUN recouvrement de pixels (2026-10-14, demande de
Bertrand -- vérifier si l'hypothèse tient dans le régime "flow" pur,
superposition cohérente, sans le raccourci spatial que le gradient de
Spike 1 semble avoir exploité sur les formes qui se chevauchaient).

4 formes creuses, mêmes types qu'avant (anneau/cadre/losange/triangle),
mais POSITIONNÉES à des offsets bien séparés sur une grille plus grande
(40x40) -- aucun pixel partagé entre aucune des 6 paires, vérifié
explicitement avant tout calcul.

PORTÉE : réutilise tous les constructeurs de formes/mécanismes déjà
  validés (offset déjà supporté sur les 4 constructeurs) -- seule
  nouveauté, le PLACEMENT des formes, pas une nouvelle primitive.
"""
import math
import sys

import torch

sys.path.insert(0, ".")
from scripts.experiment_measure_b_circle_square import (
    build_circle_outline_shape, build_square_outline_shape,
    build_diamond_outline_shape, build_triangle_outline_shape)
from scripts.experiment_measure_b_hebbian_sequence_kana import build_w_hebb_sym
from scripts.experiment_measure_b_hebbian_sequence import build_w_seq, normalized_overlap
from scripts.experiment_learn_chiral_transport import (
    build_h_learned, train_step_loss, relax_eval, D_HEAD)

GRID_SIDE = 40


def build_disjoint_shapes():
    gs = GRID_SIDE
    off = 12.0
    shapes = [
        build_circle_outline_shape(radius=4.0, thickness=1.5, grid_side=gs, offset=(-off, -off)),
        build_square_outline_shape(half_side=4.0, thickness=1.5, grid_side=gs, offset=(off, -off)),
        build_diamond_outline_shape(half_diag=5.0, thickness=1.5, grid_side=gs, offset=(off, off)),
        build_triangle_outline_shape(size=5.0, thickness=1.5, grid_side=gs, offset=(-off, off)),
    ]
    return shapes


if __name__ == "__main__":
    names = ["A", "B", "C", "D"]
    shapes = build_disjoint_shapes()
    xis = [z / z.norm() for z in shapes]

    print("=== Verification -- aucun recouvrement de pixels entre les 6 paires ===")
    all_disjoint = True
    for i in range(4):
        for j in range(i + 1, 4):
            overlap_brut = (shapes[i].conj() @ shapes[j]).abs().item()
            if overlap_brut > 1e-9:
                all_disjoint = False
            print(f"  {names[i]}-{names[j]} : recouvrement brut = {overlap_brut:.6f}  "
                  f"norme^2({names[i]})={shapes[i].norm().item()**2:.0f}  "
                  f"norme^2({names[j]})={shapes[j].norm().item()**2:.0f}")
    print(f"\nToutes les paires disjointes : {all_disjoint}\n")

    w_hebb = build_w_hebb_sym(xis)
    w_seq_manual = build_w_seq(xis)
    w_stage_terms = [torch.outer(xis[k + 1], xis[k].conj()) for k in range(3)]
    lam = 2.0 + 0.0j
    k0, gamma_time, gamma_select = 50.0, 8.0, 8.0
    dt_small_eval, n_steps_eval = 0.02, 3000
    refractory_steps = 50
    n_seeds = 20

    print("=== Reference 1 -- W_seq a la main, SANS gating (comme avant) ===")
    oks = []
    for seed in range(n_seeds):
        events = relax_eval(xis[0], w_hebb, w_seq_manual, lam, k0, gamma_time, gamma_select,
                             dt_small_eval, n_steps_eval, xis, seed=seed,
                             refractory_steps=refractory_steps)
        seq = "".join(names[i] for _, i in events[:4])
        oks.append(seq == "ABCD")
    print(f"  taux de succes = {sum(oks)/len(oks):.2f}  (ref. formes qui se chevauchaient : 0.20)\n")

    print("=== Reference 2 -- W_seq a la main, GATE (stage-dependent), comme la version 100% ===")

    def relax_gated(z0, w_hebb, w_stage_terms, lam, k0, gamma_time, gamma_select, dt_small,
                     n_steps, xis, seed, refractory_steps):
        gen = torch.Generator().manual_seed(seed)
        z = z0.clone()
        events = []
        steps_since_collapse = refractory_steps
        current_stage = 0
        for step in range(n_steps):
            w_active = w_stage_terms[min(current_stage, 2)]
            z = z + dt_small * (-z + (w_hebb @ z) + lam * (w_active @ z))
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
                    current_stage = drawn_idx
                    steps_since_collapse = 0
        return events

    oks = []
    for seed in range(n_seeds):
        events = relax_gated(xis[0], w_hebb, w_stage_terms, lam, k0, gamma_time, gamma_select,
                              dt_small_eval, n_steps_eval, xis, seed=seed,
                              refractory_steps=refractory_steps)
        seq = "".join(names[i] for _, i in events[:4])
        oks.append(seq == "ABCD")
    print(f"  taux de succes = {sum(oks)/len(oks):.2f}  (ref. formes qui se chevauchaient : 1.00)\n")

    print("=== Spike 1 (QK dagger appris) sur formes DISJOINTES ===")
    torch.manual_seed(0)
    shapes_stack = torch.stack(xis)
    n_nodes = xis[0].shape[0]
    gen_init = torch.Generator().manual_seed(0)
    q_proj = (torch.randn(D_HEAD, n_nodes, generator=gen_init, dtype=torch.float64) +
              1j * torch.randn(D_HEAD, n_nodes, generator=gen_init, dtype=torch.float64)
              ).to(torch.complex128) * 0.1
    k_proj = (torch.randn(D_HEAD, n_nodes, generator=gen_init, dtype=torch.float64) +
              1j * torch.randn(D_HEAD, n_nodes, generator=gen_init, dtype=torch.float64)
              ).to(torch.complex128) * 0.1
    q_proj.requires_grad_(True)
    k_proj.requires_grad_(True)
    optimizer = torch.optim.Adam([q_proj, k_proj], lr=0.05)

    dt_small_train, n_steps_train, n_epochs = 0.05, 12, 400
    for epoch in range(n_epochs):
        optimizer.zero_grad()
        h_learned = build_h_learned(shapes_stack, q_proj, k_proj)
        loss = train_step_loss(xis, w_hebb, h_learned, lam, dt_small_train, n_steps_train)
        loss.backward()
        q_proj.grad = q_proj.grad.resolve_conj()
        k_proj.grad = k_proj.grad.resolve_conj()
        optimizer.step()
        if epoch % 100 == 0 or epoch == n_epochs - 1:
            print(f"  epoch {epoch:4d}  loss={loss.item():.4f}")

    with torch.no_grad():
        h_learned_final = build_h_learned(shapes_stack, q_proj, k_proj)
        q = shapes_stack @ q_proj.conj().T
        k = shapes_stack @ k_proj.conj().T
        s_final = (q @ k.conj().T) / math.sqrt(D_HEAD)
        a_final = s_final - s_final.conj().T

    print("\n=== Matrice A apprise (formes disjointes) ===")
    print("        " + "  ".join(f"vers {n}" for n in names))
    for t in range(4):
        row = "  ".join(f"{a_final[t,s].abs().item():7.3f}" for s in range(4))
        print(f"  de {names[t]} : {row}")

    with torch.no_grad():
        oks = []
        for seed in range(n_seeds):
            events = relax_eval(xis[0], w_hebb, h_learned_final, lam, k0, gamma_time,
                                 gamma_select, dt_small_eval, n_steps_eval, xis, seed=seed,
                                 refractory_steps=refractory_steps)
            seq = "".join(names[i] for _, i in events[:4])
            oks.append(seq == "ABCD")
        rate = sum(oks) / len(oks)
    print(f"\nTaux de succes (H_learned, formes disjointes, {n_seeds} graines) = {rate:.2f}")
    print("Reference -- H_learned sur formes qui se chevauchaient : 0.00")

    torch.save({"q_proj": q_proj.detach(), "k_proj": k_proj.detach(),
                "h_learned": h_learned_final},
               "docs/results/learned_chiral_qk_disjoint_2026-10-14.pt")
