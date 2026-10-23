"""Étape 1 -- apprentissage différentiable de l'opérateur de transport
chiral (2026-10-13/14, suite de la discussion du 2026-10-11 sur le banc
d'essai PyTorch, confirmée par Gémini/Bertrand après la clôture du
dossier γ_select).

Objectif : remplacer `W_seq` construit À LA MAIN (`Σ_k ξ_{k+1}ξ_k†`,
uniquement les termes de transition adjacents, déjà validé -- 100% de
succès une fois gaté + sélection aiguisée) par un couplage directionnel
APPRIS via une projection type attention `QK†`, sur la dynamique
CONTINUE différentiable -- sans jamais rétropropager à travers `K_ana`
(non différentiable par construction, cf. tout le fil de travail de
cette session).

Architecture (choix explicites, à discuter si besoin) :
  - `q_proj`,`k_proj` : matrices complexes APPRISES, dimension réduite
    `d=16` (pas N=400) -- évite une paramétrisation N×N non contrainte,
    cohérent avec une tête d'attention classique.
  - Scores `S[t,s]=(Q[t]†K[s])/√d` sur les 4 formes comme "tokens".
  - `A=S-S†` -- antisymétrique EXACTE par construction (pas approximée
    comme le `W_seq` à la main, qui avait un résidu symétrique non nul,
    cf. 2026-10-11) -- cohérent avec la convention `M=R+iI`, `I`
    antisymétrique.
  - `H_learned=Σ_{t,s} A[t,s]·ξ_t ξ_s†` -- même base de construction que
    `W_seq` (combinaison de produits extérieurs des motifs stockés), mais
    coefficients appris plutôt que fixés au motif "uniquement adjacent".
  - Dynamique D'ENTRAÎNEMENT : intégrateur à fuite
    `dz/dt=-z+W_hebb·z+λ·H_learned·z` (même convention que la chaîne
    A->B->C->D, PAS la dynamique de Schrödinger pure utilisée pour
    Expérience B/Paliers -- ici on veut une vraie relaxation dirigée).
    `W_hebb` FIXE (le "R" de `M=R+iI`, mémoire déjà construite, pas
    apprise) ; seul `H_learned` (le "I") est entraîné.
  - Perte : pour chacune des 3 transitions connues (A->B, B->C, C->D),
    partir de l'état pur `ξ_k`, intégrer un nombre de pas FIXE
    (`n_steps_train`, horizon court, cohérent avec le temps de transit
    naturel ~0,5-1,5 déjà mesuré), perte = 1 - recouvrement normalisé
    avec `ξ_{k+1}` à l'horizon. Somme des 3 pertes -- teste si la
    descente de gradient DÉCOUVRE seule une structure de gating
    (coefficients appris faibles sur les termes "parasites"
    C->D-depuis-A etc.) sans qu'on la lui impose.

Évaluation (séparée de l'entraînement, jamais par rétropropagation) :
  le `H_learned` entraîné est branché TEL QUEL sur le mécanisme complet
  déjà validé (K_ana + période réfractaire + sélection aiguisée,
  `γ_select=8`), 20 graines, comparé aux références déjà établies
  (0,20 sans gating/sélection aiguisée ; 1,00 avec gating+sélection
  manuels).

PORTÉE : réutilise `build_w_hebb_sym`/les 4 constructeurs de formes
  creuses/`relax_with_kana_complex`-like boucle d'évaluation (déjà
  validés) -- nouveauté : la boucle d'entraînement par descente de
  gradient elle-même.
"""
import math
import sys

import torch

sys.path.insert(0, ".")
from scripts.experiment_measure_b_circle_square import (
    build_circle_outline_shape, build_square_outline_shape,
    build_diamond_outline_shape, build_triangle_outline_shape)
from scripts.experiment_measure_b_hebbian_sequence_kana import build_w_hebb_sym
from scripts.experiment_measure_b_hebbian_sequence import normalized_overlap

GRID_SIDE = 20
D_HEAD = 16


def build_h_learned(shapes_stack, q_proj, k_proj):
    """shapes_stack: (4,N) complexe. q_proj,k_proj: (d,N) complexes
    (parametres). Retourne H_learned (N,N) complexe, antisymetrique au
    sens i*H hermitien (A=S-S^dagger construit explicitement)."""
    q = shapes_stack @ q_proj.conj().T  # (4,d)
    k = shapes_stack @ k_proj.conj().T  # (4,d)
    d = q_proj.shape[0]
    s = (q @ k.conj().T) / math.sqrt(d)  # (4,4)
    a = s - s.conj().T  # antisymetrique exact (a^dagger = -a)
    h = torch.einsum("ts,tn,sm->nm", a, shapes_stack, shapes_stack.conj())
    return h


def train_step_loss(shapes, w_hebb, h_learned, lam, dt_small, n_steps_train):
    total_loss = 0.0
    for k in range(len(shapes) - 1):
        z = shapes[k].clone()
        for _ in range(n_steps_train):
            z = z + dt_small * (-z + (w_hebb @ z) + lam * (h_learned @ z))
        target = shapes[k + 1]
        num = (target.conj() @ z).abs() ** 2
        den = (target.norm() ** 2) * (z.norm() ** 2)
        overlap = num / den
        total_loss = total_loss + (1.0 - overlap)
    return total_loss / (len(shapes) - 1)


def relax_eval(z0, w_hebb, h_eval, lam, k0, gamma_time, gamma_select, dt_small, n_steps,
                xis, seed, refractory_steps):
    gen = torch.Generator().manual_seed(seed)
    z = z0.clone()
    collapse_events = []
    steps_since_collapse = refractory_steps
    for step in range(n_steps):
        z = z + dt_small * (-z + (w_hebb @ z) + lam * (h_eval @ z))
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
                collapse_events.append((step * dt_small, drawn_idx))
                z = xis[drawn_idx].clone()
                steps_since_collapse = 0
    return collapse_events


if __name__ == "__main__":
    torch.manual_seed(0)
    gs = GRID_SIDE
    names = ["A", "B", "C", "D"]
    shapes_list = [
        build_circle_outline_shape(radius=5.0, thickness=2.0, grid_side=gs),
        build_square_outline_shape(half_side=7.0, thickness=2.0, grid_side=gs),
        build_diamond_outline_shape(half_diag=8.0, thickness=2.0, grid_side=gs),
        build_triangle_outline_shape(size=8.0, thickness=2.0, grid_side=gs),
    ]
    xis = [z / z.norm() for z in shapes_list]
    shapes_stack = torch.stack(xis)  # (4,N)
    n_nodes = xis[0].shape[0]
    w_hebb = build_w_hebb_sym(xis)

    lam = 2.0 + 0.0j
    dt_small_train, n_steps_train = 0.05, 12  # horizon ~0.6, cf. temps de transit naturel
    n_epochs = 400
    lr = 0.05

    gen_init = torch.Generator().manual_seed(0)
    q_proj = (torch.randn(D_HEAD, n_nodes, generator=gen_init, dtype=torch.float64) +
              1j * torch.randn(D_HEAD, n_nodes, generator=gen_init, dtype=torch.float64)
              ).to(torch.complex128) * 0.1
    k_proj = (torch.randn(D_HEAD, n_nodes, generator=gen_init, dtype=torch.float64) +
              1j * torch.randn(D_HEAD, n_nodes, generator=gen_init, dtype=torch.float64)
              ).to(torch.complex128) * 0.1
    q_proj.requires_grad_(True)
    k_proj.requires_grad_(True)

    optimizer = torch.optim.Adam([q_proj, k_proj], lr=lr)

    print("=== Entrainement -- couplage directionnel appris (QK dagger) ===")
    print(f"d_head={D_HEAD}, lambda={lam}, n_steps_train={n_steps_train} "
          f"(horizon={dt_small_train*n_steps_train:.2f}), {n_epochs} epochs\n")

    for epoch in range(n_epochs):
        optimizer.zero_grad()
        h_learned = build_h_learned(shapes_stack, q_proj, k_proj)
        loss = train_step_loss(xis, w_hebb, h_learned, lam, dt_small_train, n_steps_train)
        loss.backward()
        # correctif PyTorch -- l'autograd complexe laisse parfois le
        # gradient sous forme de "tenseur conjugue non resolu" (vue, pas
        # materialise) apres backward() sur une chaine d'operations
        # utilisant .conj() -- Adam (view_as_real) ne sait pas le lire
        # directement, resolve_conj() le materialise sans changer sa valeur
        q_proj.grad = q_proj.grad.resolve_conj()
        k_proj.grad = k_proj.grad.resolve_conj()
        optimizer.step()
        if epoch % 50 == 0 or epoch == n_epochs - 1:
            print(f"  epoch {epoch:4d}  loss={loss.item():.4f}")

    with torch.no_grad():
        h_learned_final = build_h_learned(shapes_stack, q_proj, k_proj)
        q = shapes_stack @ q_proj.conj().T
        k = shapes_stack @ k_proj.conj().T
        s_final = (q @ k.conj().T) / math.sqrt(D_HEAD)
        a_final = s_final - s_final.conj().T

    print("\n=== Matrice A apprise (4x4, |A[t,s]|) -- cherche une structure de chaine ===")
    print("        " + "  ".join(f"vers {n}" for n in names))
    for t in range(4):
        row = "  ".join(f"{a_final[t,s].abs().item():7.3f}" for s in range(4))
        print(f"  de {names[t]} : {row}")

    print("\n=== Evaluation sur le mecanisme complet (K_ana + refractaire + selection aiguisee) ===")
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

    print(f"\nTaux de succes (H_learned, {n_seeds_eval} graines) = {rate:.2f}")
    print("References deja etablies :")
    print("  W_seq a la main, sans gating, sans selection aiguisee : 0.20")
    print("  W_seq a la main, gating+selection aiguisee (gamma_select=8) : 1.00")

    torch.save({"q_proj": q_proj.detach(), "k_proj": k_proj.detach(),
                "h_learned": h_learned_final}, "docs/results/learned_chiral_qk_2026-10-13.pt")
    print("\nSauvegarde : docs/results/learned_chiral_qk_2026-10-13.pt")
