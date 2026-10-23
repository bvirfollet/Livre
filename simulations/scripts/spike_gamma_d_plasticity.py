"""Spike (2026-10-05) — plasticité locale homéostatique de Γ=(γ_1..γ_128)
(amortissement par canal), sans aucune étiquette externe grammaire/concept.

Branche : explore/hermitian-krylov-collapse (suite directe du spike Krylov)
Commit final : spike(hermitian): [résultat en une ligne]

## Question
Le vecteur d'amortissement par canal Γ∈R^128 (persistant à travers les
phrases, mis à jour par une règle homéostatique locale après chaque
collapse/timeout) s'auto-organise-t-il en un profil non trivial et non
uniforme après de nombreuses expositions, SANS qu'aucune étiquette
grammaire/concept ne soit jamais fournie au mécanisme ?

## Cadre physique (validé avec Bertrand/Gémini, 2026-10-05)
- gamma_exploit (scalaire global, INCHANGÉ) : exposant de sélectivité du
  taux de saut, lambda_saut=K0*r^gamma_exploit -- gouverne QUAND le saut
  se déclenche.
- Gamma=diag(gamma_1..gamma_128) (vecteur persistant, NOUVEAU) :
  amortissement par canal dans la propagation, H_eff=W_total-i(I_T⊗Gamma)
  -- gouverne COMMENT chaque canal se dissipe pendant l'évolution.
  Implémenté par scission de Trotter (ordre 1) : propagation unitaire
  Lanczos (partie hermitienne, déjà validée) PUIS multiplication
  élément par élément par exp(-Gamma_étendu * t_elapsed), suivie d'une
  renormalisation (Gamma redistribue la concentration, ne fait pas
  perdre de probabilité dans ce premier test).
- Trace partielle : p_d = Σ_t |v_tiré(t,d)|^2 (distribution sur les 128
  canaux, somme=1).
- Règle homéostatique : gamma_d <- gamma_d + eta(n)*(lambda_cible - p_d),
  lambda_cible=1/128, clippé a [0, GAMMA_D_MAX].
  Timeout traité comme p_d=0 pour tous les canaux (dispersion pure).
- eta(n) = eta_min + (eta_0-eta_min)*exp(-n/tau) -- n = indice
  d'exposition (compteur d'exemples traités), PAS le temps physique
  interne a une trajectoire.

PORTÉE: spike exploratoire, aucune comparaison grammaire/concept encore
  faite ici (demande explicite de Gémini : observer l'auto-organisation
  d'abord, sans référence). Réutilise `lanczos_basis` du spike précédent
  (déjà validé, committé).
"""
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
torch.set_num_threads(8)
from transformers import BertTokenizer

from run_order_effect_validation import (
    D_MODEL, D_FF, MAX_POSITION, NORM_EPS, NUM_HEADS, NUM_LAYERS, TYPE_VOCAB_SIZE, VOCAB_SIZE,
    build_layer_operators,
)
from src.hermitian.embeddings import HermitianEmbeddings
from src.hermitian.layer import HermitianBertModel
from src.hermitian.norm import HermitianLayerNorm
from src.hopfield.equivalence import build_dense_attention_generator
from train_cross_attention_interface import (
    ALPHA, ATTN_BETA, DELTA, DT_MAX, DT_TOTAL, GAMMA_EXPLOIT, K0,
    HERMITIAN_MLM_CHECKPOINT, SEARCH_OFFSET, r_cross_token,
)
from spike_krylov_collapse_propagation import lanczos_basis, build_test_example
from datasets import load_dataset

M_LANCZOS = 80
LAMBDA_CIBLE = 1.0 / D_MODEL
GAMMA_D_MAX = 5.0
ETA_0, ETA_MIN, TAU = 0.2, 0.02, 50.0  # tau recalibre pour un echantillon plus grand (150 expositions)


def propagate_damped(Q, eigvals_T, eigvecs_T, coeffs0, beta0, gamma_vec, T, t_elapsed):
    """Scission de Trotter : partie unitaire (cache Lanczos) * amortissement
    par canal (exp(-gamma_d * t_elapsed)), puis renormalisation."""
    propagated = eigvecs_T @ (coeffs0 * torch.exp(-1j * eigvals_T * t_elapsed))
    z = beta0 * (Q @ propagated)  # (T*D_MODEL,) complexe, unitaire pur
    decay = torch.exp(-gamma_vec * t_elapsed)  # (D_MODEL,)
    decay_full = decay.repeat(T)  # étendu sur les T positions
    z_damped = z * decay_full
    return z_damped / z_damped.norm().clamp(min=1e-12)


def run_trajectory_with_plasticity(w_total, z0, T, gamma_vec, generator):
    Q, T_red = lanczos_basis(w_total, z0, M_LANCZOS)
    eigvals_T, eigvecs_T = torch.linalg.eigh(T_red)
    beta0 = z0.norm()
    e1 = torch.zeros(T_red.shape[0], dtype=torch.complex64)
    e1[0] = 1.0
    coeffs0 = eigvecs_T.conj().T @ e1

    t_elapsed = 0.0
    z = propagate_damped(Q, eigvals_T, eigvecs_T, coeffs0, beta0, gamma_vec, T, 0.0)
    while t_elapsed < DT_TOTAL:
        r = r_cross_token(z, T, D_MODEL)
        rate = K0 * (r ** GAMMA_EXPLOIT)
        dt_adapt = min(DT_MAX, ALPHA / (rate + DELTA))
        t_elapsed += dt_adapt
        z = propagate_damped(Q, eigvals_T, eigvecs_T, coeffs0, beta0, gamma_vec, T, t_elapsed)
        r_after = r_cross_token(z, T, D_MODEL)
        rate_after = K0 * (r_after ** GAMMA_EXPLOIT)
        p_jump = 1.0 - math.exp(-rate_after * dt_adapt) if rate_after > 0 else 0.0
        if p_jump > 0 and torch.rand((), generator=generator).item() < p_jump:
            # Born: tirage parmi les vecteurs propres COMPLETS (base originale,
            # pas le sous-espace de Lanczos) pour la trace partielle p_d --
            # on reconstruit le mode gagnant dans l'espace plein via Q.
            proj_full = eigvecs_T.conj().T @ (Q.conj().T @ z)
            probs = (proj_full.abs() ** 2)
            probs = probs / probs.sum()
            outcome = torch.multinomial(probs, 1, generator=generator).item()
            v_tire = Q @ eigvecs_T[:, outcome]  # (T*D_MODEL,) vecteur propre gagnant, espace plein
            v_tire_2d = v_tire.reshape(T, D_MODEL)
            p_d = (v_tire_2d.abs() ** 2).sum(dim=0)  # trace partielle sur t -> (D_MODEL,)
            p_d = p_d / p_d.sum().clamp(min=1e-12)
            return True, p_d
    return False, torch.zeros(D_MODEL)


def main():
    checkpoint = torch.load(HERMITIAN_MLM_CHECKPOINT, map_location="cpu")
    tokenizer = BertTokenizer.from_pretrained("prajjwal1/bert-tiny")
    embeddings = HermitianEmbeddings(
        vocab_size=VOCAB_SIZE, d_model=D_MODEL, max_position_embeddings=MAX_POSITION,
        type_vocab_size=TYPE_VOCAB_SIZE, norm_cls=HermitianLayerNorm, norm_eps=NORM_EPS,
    )
    model = HermitianBertModel(D_MODEL, NUM_HEADS, NUM_LAYERS, D_FF, norm_cls=HermitianLayerNorm, norm_eps=NORM_EPS)
    embeddings.load_state_dict(checkpoint["embeddings"])
    model.load_state_dict(checkpoint["model"])
    for module in (embeddings, model):
        module.eval()
        for p in module.parameters():
            p.requires_grad_(False)
    layer0 = model.layers[0]

    dataset = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    N_EXPOSURES = int(os.environ.get("N_EXPOSURES", "150"))
    candidates = [l for l in dataset["text"][SEARCH_OFFSET:SEARCH_OFFSET + 3000] if len(l.strip()) > 20]
    lines = []
    for l in candidates:
        T_check = len(tokenizer(l, truncation=True, max_length=64)["input_ids"])
        if T_check <= 20:  # meme filtre T<=20 que tous les tests grammaire/concept d'hier
            lines.append(l)
        if len(lines) >= N_EXPOSURES:
            break
    print(f"{len(lines)} phrases collectées pour l'exposition (T<=20, filtre identique aux tests précédents).")

    gamma_vec = torch.zeros(D_MODEL)  # depart neutre, aucune consigne externe
    generator = torch.Generator().manual_seed(4242)
    t_start = time.perf_counter()
    n_collapsed, n_timeout = 0, 0

    gamma_history = [gamma_vec.clone()]
    for n, line in enumerate(lines):
        w_total, z0, T = build_test_example(embeddings, layer0, tokenizer, line)
        collapsed, p_d = run_trajectory_with_plasticity(w_total, z0, T, gamma_vec, generator)
        n_collapsed += int(collapsed)
        n_timeout += int(not collapsed)

        eta_n = ETA_MIN + (ETA_0 - ETA_MIN) * math.exp(-n / TAU)
        gamma_vec = gamma_vec + eta_n * (LAMBDA_CIBLE - p_d)
        gamma_vec = gamma_vec.clamp(0.0, GAMMA_D_MAX)
        gamma_history.append(gamma_vec.clone())

        if (n + 1) % 10 == 0:
            print(f"  exposition {n+1}/{len(lines)} : collapse={'oui' if collapsed else 'timeout'}  "
                  f"eta={eta_n:.4f}  Gamma std={gamma_vec.std():.4f}  "
                  f"Gamma min/max={gamma_vec.min():.4f}/{gamma_vec.max():.4f}")

    print(f"\nTemps total : {time.perf_counter()-t_start:.1f}s")
    print(f"Collapses : {n_collapsed}  Timeouts : {n_timeout}")
    print(f"\n=== Profil final de Gamma (128 canaux) ===")
    print(f"  moyenne={gamma_vec.mean():.4f}  std={gamma_vec.std():.4f}  min={gamma_vec.min():.4f}  max={gamma_vec.max():.4f}")
    sorted_gamma, idx = torch.sort(gamma_vec, descending=True)
    print(f"  Top-5 canaux (gamma le plus haut) : {[(idx[i].item(), round(sorted_gamma[i].item(),4)) for i in range(5)]}")
    print(f"  Bottom-5 canaux (gamma le plus bas) : {[(idx[-i-1].item(), round(sorted_gamma[-i-1].item(),4)) for i in range(5)]}")

    # Test de non-trivialité : un profil uniforme donnerait std=0
    if gamma_vec.std().item() < 1e-3:
        print("\n  -> Gamma est resté quasi uniforme -- pas d'auto-organisation détectée.")
    else:
        print(f"\n  -> Gamma s'est différencié entre canaux (std={gamma_vec.std():.4f} > 0) -- auto-organisation détectée.")

    torch.save({"gamma_history": torch.stack(gamma_history), "gamma_final": gamma_vec},
               "docs/results/gamma_d_plasticity_spike_2026-10-05.pt")


if __name__ == "__main__":
    main()
