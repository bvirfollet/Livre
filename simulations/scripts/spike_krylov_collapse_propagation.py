"""Spike (2026-10-05) — propagation de Krylov/Lanczos en remplacement de
`eigh` pour la dynamique de collapse (`run_adaptive_collapse`).

Branche : explore/hermitian-krylov-collapse
Commit final : spike(hermitian): [résultat en une ligne], squash avant merge

## Question
Une propagation par sous-espace de Krylov (Lanczos, produits matrice-
vecteur répétés z,Wz,W²z,...) peut-elle reproduire fidèlement la
dynamique de collapse actuelle (évolution unitaire + déclenchement
R_cross + tirage de Born) sans jamais diagonaliser W_total dans sa
totalité, à un coût de calcul nettement inférieur ?

## Contraintes identifiées a priori
- W_total reste une matrice DENSE (construite par produit de Kronecker,
  pas creuse) -- Lanczos résout le coût CUBIQUE de la diagonalisation
  complète (O(N³) -> O(m·N²), N=T·D_MODEL) mais pas encore la question
  plus profonde d'un couplage réellement LOCAL/creux (ça resterait un
  second chantier, hors de portée de ce spike).
- Le tirage de Born en fin de trajectoire nécessite les quelques modes
  dominants, pas la base complète -- Lanczos les fournit naturellement
  via la diagonalisation (bon marché, m×m) de la matrice tridiagonale
  réduite.

## Protocole de test minimal
- [ ] Vérification 1 : fidélité de la propagation unitaire seule
      (||z_lanczos(dt)-z_exact(dt)|| pour plusieurs m, sur des exemples
      réels du cache)
- [ ] Vérification 2 : fidélité de la trajectoire complète (R_cross(t),
      temps de collapse) sur quelques exemples, Lanczos vs eigh exact
- [ ] Vérification 3 : comparaison de coût (temps CPU, un eigh complet
      vs construction+propagation Lanczos)

## Résultat (2026-10-05)
- Réponse : PARTIEL (validé pour suite)
- Fidélité : bonne à m=80 (erreur relative ~3e-5 en propagation simple ;
  écart de R_cross(t) <0,03 sur trajectoire complète ; collapse
  reproduit exactement au même instant sur l'exemple court T=12).
- Coût, mesure fiable (confirmée 7 fois, données variées T=64, même
  réglage torch.set_num_threads(8)) : eigh≈100s contre construction
  Lanczos (m=80)≈8,5-9s -- gain réel ~11-12x.
- Anomalie rencontrée et NON expliquée : un appel eigh dans la boucle
  de la Vérification 2 a donné 2,8s au lieu de 100s, reproductible dans
  ce contexte précis. Hypothèse de Gémini (longueur T différente de 64)
  testée et RÉFUTÉE (T=64 confirmé directement). Cause réelle non
  identifiée -- ne pas se fier à ce chiffre, la mesure de contrôle fait foi.
- Contrainte découverte : le sous-espace de Krylov doit être construit
  UNE SEULE FOIS par trajectoire (W_total fixe), jamais reconstruit à
  chaque pas adaptatif -- erreur faite dans une première version de ce
  spike, corrigée (sinon le gain s'inverse complètement, Lanczos devient
  plus lent que eigh).
- Hors de portée de ce spike : passage à l'échelle au-delà de T=64 ;
  couplage inter-tokens local (mean-field, mis de côté dès le départ) ;
  cause de l'anomalie de cache/threading non résolue.
- Impact sur le design : W_total reste une matrice DENSE (pas creuse) --
  Lanczos résout le coût CUBIQUE de eigh, pas encore la question plus
  profonde d'un couplage réellement local/creux (second chantier séparé).
- Condition de succès pour le feat : remplacer build_cached_examples
  (eigh global) par une construction Lanczos unique par exemple (m=80),
  réutilisée pour toute la trajectoire de collapse -- gain attendu
  ~11-12x sur le précompute, sans changer la dynamique physique étudiée.

## Décision
- [x] Le feat peut démarrer tel que spécifié (remplacement eigh->Lanczos
      dans build_cached_examples, m=80, construction unique par exemple)
- [ ] Le feat nécessite une adaptation (décrire)
- [ ] Bloquer — contrainte insurmontable dans le scope actuel
"""
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
torch.set_num_threads(8)  # cf. docs/DevPlan.md -- eigh s'effondre a 16 threads (contention), 8 quasi optimal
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
from datasets import load_dataset
from transformers import BertTokenizer as _BT


def lanczos_basis(W, v0, m):
    """Construit la base de Krylov orthonormée (m vecteurs) et la matrice
    tridiagonale réduite T (m,m) telle que W restreinte à ce sous-espace
    soit approximée par T -- réorthogonalisation complète à chaque pas
    (coût O(m^2 n), affordable pour m petit).

    PORTÉE: W hermitien complexe (T_eff, T_eff), v0 normalisé.
    """
    n = v0.shape[0]
    Q = torch.zeros(n, m, dtype=torch.complex64)
    alphas, betas = [], []
    q = v0 / v0.norm()
    Q[:, 0] = q
    q_prev = torch.zeros_like(v0)
    beta_prev = 0.0
    m_eff = m
    for j in range(m):
        w = W @ Q[:, j]
        a = (Q[:, j].conj() @ w).real.item()
        alphas.append(a)
        w = w - a * Q[:, j] - (beta_prev * q_prev if j > 0 else 0)
        # reorthogonalisation complete contre toute la base deja construite
        for k in range(j + 1):
            w = w - (Q[:, k].conj() @ w) * Q[:, k]
        b = w.norm().item()
        if j < m - 1:
            if b < 1e-10:
                m_eff = j + 1
                break
            q_prev = Q[:, j]
            beta_prev = b
            Q[:, j + 1] = w / b
            betas.append(b)
    T = torch.diag(torch.tensor(alphas[:m_eff], dtype=torch.float32))
    for i, b in enumerate(betas[:m_eff - 1]):
        T[i, i + 1] = b
        T[i + 1, i] = b
    return Q[:, :m_eff], T.to(torch.complex64)


def lanczos_propagate(W, z, dt, m):
    Q, T = lanczos_basis(W, z, m)
    eigvals_T, eigvecs_T = torch.linalg.eigh(T)  # (m,m), bon marche
    beta0 = z.norm()
    e1 = torch.zeros(T.shape[0], dtype=torch.complex64)
    e1[0] = 1.0
    coeffs_in_T_eigbasis = eigvecs_T.conj().T @ e1
    propagated = eigvecs_T @ (coeffs_in_T_eigbasis * torch.exp(-1j * eigvals_T * dt))
    return beta0 * (Q @ propagated), Q, eigvals_T, eigvecs_T


def build_test_example(embeddings, layer0, tokenizer, line):
    enc = tokenizer(line, return_tensors="pt", truncation=True, max_length=64)
    input_ids = enc["input_ids"]
    T = input_ids.shape[1]
    with torch.no_grad():
        x_real, x_imag = embeddings(input_ids)
        q_r, q_i = layer0.attention.q_proj(x_real, x_imag)
        k_r, k_i = layer0.attention.k_proj(x_real, x_imag)
    w_att_dense = build_dense_attention_generator(q_r[0], q_i[0], k_r[0], k_i[0], beta=ATTN_BETA)
    _, w_ffn = build_layer_operators(layer0, x_real, x_imag)
    w_total = w_att_dense + w_ffn
    z0 = torch.complex(x_real[0], x_imag[0]).reshape(-1).to(torch.complex64)
    z0 = z0 / z0.norm()
    return w_total, z0, T


def main():
    t_start_spike = time.perf_counter()
    checkpoint = torch.load(HERMITIAN_MLM_CHECKPOINT, map_location="cpu")
    tokenizer = _BT.from_pretrained("prajjwal1/bert-tiny")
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
    lines = [l for l in dataset["text"][SEARCH_OFFSET:SEARCH_OFFSET + 50] if len(l.strip()) > 30][:5]

    print("=== Mesure de controle : eigh sur plusieurs exemples DIFFERENTS de meme taille (T=64) ===")
    print("    (teste si l'effet d'echauffement persiste sur des donnees differentes, pas seulement en repetant la meme matrice)")
    for idx in (0, 1, 3, 4):
        w_total_d, _, T_d = build_test_example(embeddings, layer0, tokenizer, lines[idx])
        t0 = time.perf_counter()
        torch.linalg.eigh(w_total_d)
        print(f"  ligne {idx} (T={T_d}) eigh : {(time.perf_counter()-t0)*1000:.1f}ms")

    SKIP_VERIF1 = os.environ.get("SKIP_VERIF1") == "1"
    print("=== Vérification 1 : fidélité de la propagation unitaire seule ===")
    if SKIP_VERIF1:
        print("  (ignorée, déjà mesurée lors du run précédent)")
    for i, line in enumerate([] if SKIP_VERIF1 else lines):
        w_total, z0, T = build_test_example(embeddings, layer0, tokenizer, line)
        n = w_total.shape[0]
        t0 = time.perf_counter()
        eigvals_ref, eigvecs_ref = torch.linalg.eigh(w_total)
        t_eigh = time.perf_counter() - t0

        def exact_propagate(z, dt):
            c = eigvecs_ref.conj().T @ z
            c = c * torch.exp(-1j * eigvals_ref * dt)
            return eigvecs_ref @ c

        dt_test = 1.0
        z_exact = exact_propagate(z0, dt_test)

        print(f"\nExemple {i+1} (T={T}, n={n}, eigh={t_eigh*1000:.1f}ms)")
        for m in (10, 20, 40, 80):
            if m >= n:
                continue
            t0 = time.perf_counter()
            z_lanczos, _, _, _ = lanczos_propagate(w_total, z0, dt_test, m)
            t_lanczos = time.perf_counter() - t0
            err = (z_lanczos - z_exact).norm().item() / z_exact.norm().item()
            print(f"  m={m:>3} : erreur relative={err:.6f}  temps={t_lanczos*1000:.1f}ms  "
                  f"(gain vs eigh = x{t_eigh/t_lanczos:.1f})")

    print("\n\n=== Vérification 2 (corrigée) : construction UNIQUE par trajectoire, évaluation à t cumulé ===")
    M_LANCZOS = 80
    for i, line in enumerate(lines[:3]):
        w_total, z0, T = build_test_example(embeddings, layer0, tokenizer, line)
        eigvals_ref, eigvecs_ref = torch.linalg.eigh(w_total)

        def apply_phase_exact(z, dt):
            c = eigvecs_ref.conj().T @ z
            c = c * torch.exp(-1j * eigvals_ref * dt)
            return eigvecs_ref @ c

        gen_ref = torch.Generator().manual_seed(1234)
        gen_lcz = torch.Generator().manual_seed(1234)

        def run_trajectory(propagate_fn, generator):
            z = z0.clone()
            t_elapsed = 0.0
            r_trace = []
            while t_elapsed < DT_TOTAL:
                r = r_cross_token(z, T, D_MODEL)
                r_trace.append(r)
                rate = K0 * (r ** GAMMA_EXPLOIT)
                dt_adapt = min(DT_MAX, ALPHA / (rate + DELTA))
                z = propagate_fn(z, dt_adapt)
                t_elapsed += dt_adapt
                r_after = r_cross_token(z, T, D_MODEL)
                rate_after = K0 * (r_after ** GAMMA_EXPLOIT)
                p_jump = 1.0 - math.exp(-rate_after * dt_adapt) if rate_after > 0 else 0.0
                if p_jump > 0 and torch.rand((), generator=generator).item() < p_jump:
                    return True, t_elapsed, r_trace
            return False, t_elapsed, r_trace

        t0 = time.perf_counter()
        collapsed_ref, t_ref, r_trace_ref = run_trajectory(apply_phase_exact, gen_ref)
        t_ref_wall = time.perf_counter() - t0

        # Construction UNIQUE du sous-espace de Krylov depuis z0 (W fixe
        # pour toute la trajectoire) -- plus de reconstruction par pas.
        t0 = time.perf_counter()
        Q_once, T_once = lanczos_basis(w_total, z0, M_LANCZOS)
        eigvals_T, eigvecs_T = torch.linalg.eigh(T_once)
        beta0 = z0.norm()
        e1 = torch.zeros(T_once.shape[0], dtype=torch.complex64)
        e1[0] = 1.0
        coeffs0 = eigvecs_T.conj().T @ e1
        t_build = time.perf_counter() - t0

        def propagate_from_cache(t_elapsed):
            propagated = eigvecs_T @ (coeffs0 * torch.exp(-1j * eigvals_T * t_elapsed))
            return beta0 * (Q_once @ propagated)

        def run_trajectory_lanczos_cached(generator):
            t_elapsed = 0.0
            r_trace = []
            z = propagate_from_cache(0.0)
            while t_elapsed < DT_TOTAL:
                r = r_cross_token(z, T, D_MODEL)
                r_trace.append(r)
                rate = K0 * (r ** GAMMA_EXPLOIT)
                dt_adapt = min(DT_MAX, ALPHA / (rate + DELTA))
                t_elapsed += dt_adapt
                z = propagate_from_cache(t_elapsed)
                r_after = r_cross_token(z, T, D_MODEL)
                rate_after = K0 * (r_after ** GAMMA_EXPLOIT)
                p_jump = 1.0 - math.exp(-rate_after * dt_adapt) if rate_after > 0 else 0.0
                if p_jump > 0 and torch.rand((), generator=generator).item() < p_jump:
                    return True, t_elapsed, r_trace
            return False, t_elapsed, r_trace

        t0 = time.perf_counter()
        collapsed_lcz, t_lcz, r_trace_lcz = run_trajectory_lanczos_cached(gen_lcz)
        t_lcz_wall = time.perf_counter() - t0 + t_build

        n_common = min(len(r_trace_ref), len(r_trace_lcz))
        r_diff = max(abs(a - b) for a, b in zip(r_trace_ref[:n_common], r_trace_lcz[:n_common])) if n_common else float("nan")

        print(f"\nExemple {i+1} : eigh={'collapse' if collapsed_ref else 'timeout'} à t={t_ref:.3f} "
              f"({t_ref_wall*1000:.1f}ms) | Lanczos m={M_LANCZOS}={'collapse' if collapsed_lcz else 'timeout'} "
              f"à t={t_lcz:.3f} ({t_lcz_wall*1000:.1f}ms, gain x{t_ref_wall/t_lcz_wall:.1f})")
        print(f"  Écart max sur R_cross(t) (pas communs, n={n_common}) : {r_diff:.6f}")

    print(f"\n\nTemps total du spike : {time.perf_counter()-t_start_spike:.1f}s")


if __name__ == "__main__":
    main()
