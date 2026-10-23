"""Spike 1b -- même apprentissage QK† que Spike 1, mais diagonale de
`A` forcée à ZÉRO (pas seulement purement imaginaire, qui était déjà
automatique par anti-hermiticité) -- hypothèse de Bertrand, 2026-10-14 :
même règle canonique de Hebb que pour `W_hebb` (`R`, déjà diagonale
nulle partout dans ce projet). Un terme diagonal non nul
`A[k,k]=iω_k` donne une précession de phase LOCALE, qui ne nécessite
aucun échange avec les autres nœuds (`dz_k/dt ⊃ iω_k·z_k`) -- en forçant
la diagonale à zéro, toute dynamique rotationnelle devient
obligatoirement relationnelle. Teste si ça empêche le repli du gradient
sur un vortex local fermé (diagnostiqué sur Spike 1 : `|A[B,B]|≈73` ou
`|A[B,D]|≈130` selon le jeu de formes).

Reprend la configuration formes DISJOINTES (2026-10-14, la plus propre
-- écarte déjà le recouvrement géométrique comme facteur).

PORTÉE : réutilise `build_h_learned`/`train_step_loss`/`relax_eval`
  (déjà validés, Spike 1) -- seule différence, un masque diagonal
  appliqué à `A` avant de construire `H_learned`.
"""
import math
import sys

import torch

sys.path.insert(0, ".")
from scripts.experiment_disjoint_shapes_chiral import build_disjoint_shapes
from scripts.experiment_measure_b_hebbian_sequence_kana import build_w_hebb_sym
from scripts.experiment_learn_chiral_transport import train_step_loss, relax_eval, D_HEAD


def build_h_learned_zero_diag(shapes_stack, q_proj, k_proj):
    q = shapes_stack @ q_proj.conj().T
    k = shapes_stack @ k_proj.conj().T
    d = q_proj.shape[0]
    s = (q @ k.conj().T) / math.sqrt(d)
    a = s - s.conj().T
    a = a * (1.0 - torch.eye(a.shape[0], dtype=a.dtype))  # masque diagonale -> 0 exact
    h = torch.einsum("ts,tn,sm->nm", a, shapes_stack, shapes_stack.conj())
    return h, a


if __name__ == "__main__":
    torch.manual_seed(0)
    names = ["A", "B", "C", "D"]
    shapes = build_disjoint_shapes()
    xis = [z / z.norm() for z in shapes]
    shapes_stack = torch.stack(xis)
    n_nodes = xis[0].shape[0]
    w_hebb = build_w_hebb_sym(xis)

    lam = 2.0 + 0.0j
    dt_small_train, n_steps_train = 0.05, 12
    n_epochs = 400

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

    print("=== Spike 1b -- QK dagger, diagonale de A forcee a zero ===")
    print(f"formes disjointes, d_head={D_HEAD}, lambda={lam}, {n_epochs} epochs\n")

    for epoch in range(n_epochs):
        optimizer.zero_grad()
        h_learned, a = build_h_learned_zero_diag(shapes_stack, q_proj, k_proj)
        loss = train_step_loss(xis, w_hebb, h_learned, lam, dt_small_train, n_steps_train)
        loss.backward()
        q_proj.grad = q_proj.grad.resolve_conj()
        k_proj.grad = k_proj.grad.resolve_conj()
        optimizer.step()
        if epoch % 50 == 0 or epoch == n_epochs - 1:
            print(f"  epoch {epoch:4d}  loss={loss.item():.4f}")

    with torch.no_grad():
        h_learned_final, a_final = build_h_learned_zero_diag(shapes_stack, q_proj, k_proj)

    print("\n=== Matrice A apprise (diagonale forcee a 0) ===")
    print("        " + "  ".join(f"vers {n}" for n in names))
    for t in range(4):
        row = "  ".join(f"{a_final[t,s].abs().item():7.3f}" for s in range(4))
        print(f"  de {names[t]} : {row}")
    print(f"\nTrace(A) = {a_final.trace().item():.6f}  (doit etre exactement 0)")

    print("\n=== Evaluation sur le mecanisme complet ===")
    k0_eval, gamma_time_eval, gamma_select_eval = 50.0, 8.0, 8.0
    refractory_steps_eval = 50
    dt_small_eval, n_steps_eval = 0.02, 3000
    n_seeds_eval = 20

    with torch.no_grad():
        oks = []
        for seed in range(n_seeds_eval):
            events = relax_eval(xis[0], w_hebb, h_learned_final, lam, k0_eval, gamma_time_eval,
                                 gamma_select_eval, dt_small_eval, n_steps_eval, xis,
                                 seed=seed, refractory_steps=refractory_steps_eval)
            seq = "".join(names[i] for _, i in events[:4])
            oks.append(seq == "ABCD")
            if seed < 5:
                print(f"  graine {seed} : sequence={seq}  succes={seq=='ABCD'}")
        rate = sum(oks) / len(oks)

    print(f"\nTaux de succes (H_learned, diagonale nulle, {n_seeds_eval} graines) = {rate:.2f}")
    print("References deja etablies (formes disjointes) :")
    print("  W_seq a la main, sans gating : 0.00")
    print("  W_seq a la main, gate (mecanisme a 100%) : 1.00")
    print("  H_learned Spike 1 (diagonale libre, purement imaginaire) : 0.00")

    torch.save({"q_proj": q_proj.detach(), "k_proj": k_proj.detach(),
                "h_learned": h_learned_final, "a": a_final},
               "docs/results/learned_chiral_qk_zerodiag_2026-10-14.pt")
