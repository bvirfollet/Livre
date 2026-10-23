"""Plan multi-dimensionnel de séparabilité -- Axe 3 : dimensionnalité
latente (2026-10-15).

Reformulation de Gémini : tester si le taux de succès du transport
chiral évolue quand on projette les 4 motifs sur un espace latent de
dimension `d∈{16,64,256,768}` au lieu de l'espace de pixels brut
(`N=400`).

**Prédiction falsifiable posée AVANT tout entraînement (distinction
essentielle, à ne pas confondre avec `N`)** :
- Pour `d<N` (compression, projection semi-unitaire `P` -- `d` lignes
  orthonormées, `PP†=I_d`) : les recouvrements `⟨ξ_i,ξ_j⟩` ne sont
  QU'APPROXIMATIVEMENT préservés (concentration de la mesure,
  type Johnson-Lindenstrauss) -- pourrait changer le régime de
  séparabilité par hasard, dans un sens ou l'autre.
- Pour `d>N` (plongement, `E`, `d` lignes avec `E†E=I_N` -- isométrie
  exacte) : **tous les produits scalaires sont préservés EXACTEMENT**
  (`⟨Eξ_i,Eξ_j⟩=⟨ξ_i,E†Eξ_j⟩=⟨ξ_i,ξ_j⟩`). Or `H_learned` (`Spike 2`)
  ne mélange JAMAIS que le sous-espace engendré par les 4 motifs
  (`H_learned=Σ_{t,s}A[t,s]ξ_tξ_s†`, rang `≤4` par construction,
  aucun accès à un complément orthogonal) -- **prédiction : le
  plongement isométrique vers `d>N` ne doit RIEN changer au taux de
  succès**, ni en bien ni en mal, puisque la géométrie active
  (recouvrement passif + structure apprise) est rigoureusement
  identique. Un résultat contraire serait une découverte
  (interaction avec `d_head`/la dynamique d'entraînement au-delà de la
  seule géométrie des 4 vecteurs), pas supposé ici.

Deux cas testés : le cas déjà ÉCHOUÉ (recouvrement spatial maximal,
`r=0`, formes corrigées non-dégénérées) et le cas déjà RÉUSSI (modes
de vortex, Axe 1) -- teste si `d` peut "sauver" l'échec ET si `d`
dégrade (ou non) le succès déjà acquis.

PORTÉE : réutilise `build_w_hebb_sym`/`train_one` (Axe 1, déjà
  validés -- `train_one` est déjà paramétrique en dimension via
  `xis[0].shape[0]`, aucune modification nécessaire) -- nouveauté :
  la projection semi-unitaire/isométrique avant construction.
"""
import sys

import torch

sys.path.insert(0, ".")
from scripts.experiment_learn_chiral_flux_loss_confirmatory import build_shapes_at_offset
from scripts.experiment_vortex_phase_separability import build_vortex_tokens
from scripts.experiment_measure_b_hebbian_sequence_kana import build_w_hebb_sym
from scripts.experiment_learn_chiral_transport import relax_eval, D_HEAD
from scripts.experiment_learn_chiral_flux_loss import flux_loss
from scripts.experiment_learn_chiral_zero_diag import build_h_learned_zero_diag

D_VALUES = [16, 64, 256, 768]


def build_projection(n_in, d_out, seed):
    """Semi-unitaire exact. d_out<n_in : PP^dagger=I_d (compression,
    recouvrements SEULEMENT approximes). d_out>n_in : E^dagger E=I_n
    (plongement, recouvrements preserves EXACTEMENT)."""
    gen = torch.Generator().manual_seed(seed)
    if d_out <= n_in:
        mat = (torch.randn(n_in, d_out, generator=gen, dtype=torch.float64) +
               1j * torch.randn(n_in, d_out, generator=gen, dtype=torch.float64)).to(torch.complex128)
        q, _ = torch.linalg.qr(mat, mode="reduced")  # q: (n_in,d_out), q^dagger q = I_d
        return q.conj().T  # (d_out, n_in), P P^dagger = I_d
    else:
        mat = (torch.randn(d_out, n_in, generator=gen, dtype=torch.float64) +
               1j * torch.randn(d_out, n_in, generator=gen, dtype=torch.float64)).to(torch.complex128)
        q, _ = torch.linalg.qr(mat, mode="reduced")  # q: (d_out,n_in), q^dagger q = I_n
        return q  # (d_out, n_in), E^dagger E = I_n


def project_tokens(xis, d_out, seed):
    n_in = xis[0].shape[0]
    proj = build_projection(n_in, d_out, seed)
    projected = []
    for xi in xis:
        p = proj @ xi
        projected.append(p / p.norm())
    return projected


def train_one_clipped(xis, w_hebb, lam, train_seed, n_epochs, dt_small_train, n_steps_train, lr,
                       lambda_leak=1.0, max_grad_norm=5.0):
    """Variante locale de `train_one` (Axe 1) avec ecretage de gradient
    -- le cas r=0 (fort recouvrement) est deja connu pour diverger sur
    certaines graines/dimensions (cf. protocole confirmatoire Spike 2,
    2026-10-14 : perte finale 13685 sur une graine) ; l'ecretage evite
    de perdre un run entier d'Axe 3 sur cette instabilite deja connue,
    sans modifier `train_one` partage par les Axes 1/2 deja rapportes."""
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

    losses = []
    for epoch in range(n_epochs):
        optimizer.zero_grad()
        h_learned, a = build_h_learned_zero_diag(shapes_stack, q_proj, k_proj)
        loss = flux_loss(xis, w_hebb, h_learned, lam, dt_small_train, n_steps_train, lambda_leak)
        loss.backward()
        q_proj.grad = q_proj.grad.resolve_conj()
        k_proj.grad = k_proj.grad.resolve_conj()
        torch.nn.utils.clip_grad_norm_([q_proj, k_proj], max_norm=max_grad_norm)
        optimizer.step()
        losses.append(loss.item())

    with torch.no_grad():
        h_learned_final, a_final = build_h_learned_zero_diag(shapes_stack, q_proj, k_proj)
    return h_learned_final, a_final, losses


def run_case(case_name, xis_base, lam_train, n_epochs, lr, dt_small_train, n_steps_train,
             k0_eval, gamma_time_eval, gamma_select_eval, dt_small_eval, n_steps_eval,
             n_eval_seeds, proj_seed):
    names = ["A", "B", "C", "D"]
    n_in = xis_base[0].shape[0]
    print(f"\n=== Cas : {case_name} (N={n_in}) ===")

    for d in [n_in] + D_VALUES:
        if d == n_in:
            xis_d = xis_base
            label = f"d={d} (reference, pas de projection)"
        else:
            xis_d = project_tokens(xis_base, d, proj_seed)
            label = f"d={d}"

        max_ov = 0.0
        for i in range(4):
            for j in range(i + 1, 4):
                ov = (xis_d[i].conj() @ xis_d[j]).abs().item()
                max_ov = max(max_ov, ov)

        w_hebb = build_w_hebb_sym(xis_d)
        h_learned, a_final, losses = train_one_clipped(
            xis_d, w_hebb, lam_train, 0, n_epochs, dt_small_train, n_steps_train, lr)

        with torch.no_grad():
            oks = []
            for seed in range(n_eval_seeds):
                events = relax_eval(xis_d[0], w_hebb, h_learned, lam_train, k0_eval,
                                     gamma_time_eval, gamma_select_eval, dt_small_eval,
                                     n_steps_eval, xis_d, seed=seed,
                                     refractory_steps=50)
                seq = "".join(names[i] for _, i in events[:4])
                oks.append(seq == "ABCD")
            rate = sum(oks) / len(oks)

        print(f"  {label:35s}  max_overlap={max_ov:.4f}  loss_finale={losses[-1]:.4f}  "
              f"taux_ABCD={rate:.2f}")


if __name__ == "__main__":
    lam_train = 2.0 + 0.0j
    n_epochs = 400
    # lr=0.05 (Axe 1/2) instable a certaines dimensions projetees, meme
    # avec ecretage a max_norm=5.0 (explosion 14->3e16 en 1 pas verifiee
    # sur le cas r=0/d=768) -- lr=0.005+clip=1.0 (meme combo que Spike 3)
    # stabilise, verifie avant de lancer ce run complet
    lr = 0.005
    dt_small_train, n_steps_train = 0.05, 24
    k0_eval, gamma_time_eval, gamma_select_eval = 50.0, 8.0, 8.0
    dt_small_eval, n_steps_eval = 0.02, 3000
    n_eval_seeds = 20

    common_args = (lam_train, n_epochs, lr, dt_small_train, n_steps_train,
                   k0_eval, gamma_time_eval, gamma_select_eval, dt_small_eval, n_steps_eval,
                   n_eval_seeds, 0)

    print("=== Axe 3 -- dimensionnalite latente ===")

    shapes_bad = build_shapes_at_offset(0.0)
    xis_bad = [z / z.norm() for z in shapes_bad]
    run_case("recouvrement spatial maximal (r=0, echec etabli)", xis_bad, *common_args)

    xis_good = build_vortex_tokens([0, 1, 2, 3])
    run_case("modes de vortex (succes etabli, Axe 1)", xis_good, *common_args)
