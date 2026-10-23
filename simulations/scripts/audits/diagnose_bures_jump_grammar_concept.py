"""Distance de Bures/Fisher-Rao au moment du saut de collapse — grammaire
vs concept (2026-10-05).

Origine : suite du travail de stabilisation du tenseur métrique
(contribution Gémini `Geodesique_Riemann`). Sous l'évolution unitaire pure
de `run_adaptive_collapse`, les modules |c_k| (donc λ_k=|c_k|^2) sont
EXACTEMENT constants -- seule la phase tourne. Le terme de Bures/Fisher-Rao
ne peut donc pas être mesuré comme un taux continu (dλ/dt=0 presque
partout) : il faut mesurer un ÉCART DISCRET au moment précis du saut de
collapse (événement stochastique, règle de Born), pas une dérivée.

Méthode : pour une transition finie entre deux distributions de
probabilité sur le simplexe (λ_avant -> λ_après, ici λ_après = état
localisé sur le mode choisi `m`), la distance géodésique EXACTE de
Fisher-Rao a une forme fermée connue :

    d_FR(p,q) = 2*arccos(Σ_k sqrt(p_k q_k))

Comme λ_après est one-hot sur `m` (q_k=δ_km), ceci se réduit à :

    d_FR = 2*arccos(sqrt(λ_avant[m]))

-- interprétation directe : si le mode choisi `m` dominait déjà fortement
juste avant le saut (collapse "doux", quasi prédécidé), λ_avant[m]≈1,
distance≈0 ; si `m` n'était pas le mode dominant au moment du tirage de
Born (collapse "dur", surprenant), distance proche de π.

Le terme de jauge (rotation de la base propre elle-même) est IGNORÉ ici
-- `W_total`/`eigvecs` sont figés pour un exemple donné pendant toute la
dynamique de collapse (générateur gelé), seule la distribution de
coefficients sur cette base fixe change. Le terme de jauge ne devient
pertinent que si la base elle-même change (ex. pendant un entraînement
qui modifierait les poids), hors de portée de ce test.

PORTÉE: réutilise `run_adaptive_collapse_timed` (diagnose_grammar_concept_dynamics.py),
  étendu pour capturer λ_avant (distribution de Born complète sur tous
  les modes, juste avant le saut) et l'issue `m` tirée.
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from transformers import BertTokenizer

from run_order_effect_validation import D_MODEL, MAX_POSITION, NORM_EPS, TYPE_VOCAB_SIZE, VOCAB_SIZE, NUM_HEADS, NUM_LAYERS, D_FF
from src.hermitian.embeddings import HermitianEmbeddings
from src.hermitian.layer import HermitianBertModel
from src.hermitian.norm import HermitianLayerNorm
from train_cross_attention_interface import (
    ALPHA, DELTA, DT_MAX, DT_TOTAL, GAMMA_EXPLOIT, K0, HERMITIAN_MLM_CHECKPOINT,
    N_VAL, SEARCH_OFFSET, build_cached_examples, r_cross_token,
)
from diagnose_grammar_concept_dynamics import classify_fixed

M_TRIALS = 100


def run_adaptive_collapse_with_jump_distance(eigvals, eigvecs, z0, T, generator, gamma):
    """Comme `run_adaptive_collapse`, mais capture la distance de
    Fisher-Rao du saut si collapse il y a."""
    def apply_phase(z, dt):
        c = eigvecs.conj().T @ z
        c = c * torch.exp(-1j * eigvals * dt)
        return eigvecs @ c

    z = z0.clone()
    t_elapsed = 0.0
    while t_elapsed < DT_TOTAL:
        r = r_cross_token(z, T, D_MODEL)
        rate = K0 * (r ** gamma)
        dt_adapt = min(DT_MAX, ALPHA / (rate + DELTA))
        z = apply_phase(z, dt_adapt)
        t_elapsed += dt_adapt
        r_after = r_cross_token(z, T, D_MODEL)
        rate_after = K0 * (r_after ** gamma)
        p_jump = 1.0 - math.exp(-rate_after * dt_adapt) if rate_after > 0 else 0.0
        if p_jump > 0 and torch.rand((), generator=generator).item() < p_jump:
            proj_env = eigvecs.conj().T @ z
            probs = (proj_env.abs() ** 2)
            probs = probs / probs.sum()
            outcome = torch.multinomial(probs, 1, generator=generator).item()
            lambda_avant_m = probs[outcome].item()
            d_fr = 2 * math.acos(min(1.0, max(0.0, math.sqrt(lambda_avant_m))))
            return True, d_fr
    return False, None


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

    mask_generator = torch.Generator().manual_seed(1337)
    print(f"Construction du jeu de validation commun (WikiText-2, offset={SEARCH_OFFSET}, N={N_VAL})...")
    val_cached, _ = build_cached_examples(embeddings, layer0, tokenizer, N_VAL, SEARCH_OFFSET, mask_generator)

    dynamics_generator = torch.Generator().manual_seed(9292)  # distinct de 9191 (test precedent)
    distances = {"grammaire": [], "concept": []}
    counts = {"grammaire": 0, "concept": 0}

    for ex in val_cached:
        word = tokenizer.convert_ids_to_tokens([ex["label_id"]])[0]
        cat = classify_fixed(word)
        counts[cat] += 1
        for _ in range(M_TRIALS):
            collapsed, d_fr = run_adaptive_collapse_with_jump_distance(
                ex["eigvals"], ex["eigvecs"], ex["z0"], ex["T"], dynamics_generator, GAMMA_EXPLOIT)
            if collapsed:
                distances[cat].append(d_fr)

    print(f"\nRépartition : grammaire={counts['grammaire']}  concept={counts['concept']}")
    print(f"M={M_TRIALS} trajectoires Monte-Carlo par exemple\n")

    stats = {}
    for cat in ("grammaire", "concept"):
        t = torch.tensor(distances[cat])
        stats[cat] = (t.mean().item(), t.std().item(), t.shape[0])
        print(f"=== {cat} (n_sauts={t.shape[0]}) ===")
        print(f"  Distance de Fisher-Rao du saut (2*arccos(sqrt(lambda_avant[m]))) : "
              f"moyenne={t.mean():.4f}  médiane={t.median():.4f}  std={t.std():.4f}  "
              f"(max possible = pi = {math.pi:.4f})")

    m1, s1, k1 = stats["grammaire"]
    m2, s2, k2 = stats["concept"]
    se = (s1 ** 2 / k1 + s2 ** 2 / k2) ** 0.5
    z = (m1 - m2) / se if se > 0 else float("nan")
    print(f"\n=== Comparaison ===")
    print(f"  Écart (grammaire - concept) = {m1-m2:+.4f}  z = {z:.2f}")


if __name__ == "__main__":
    main()
