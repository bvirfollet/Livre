"""Test dynamique grammaire vs concept — effondrement rythmé (2026-10-04).

Origine : objection de Gémini — les mesures précédentes (entropie de
`amp_sq`, cohérence sémantique) portent toutes sur une projection
STATIQUE (`superposed_mode_projection`), qui ne peut rien dire sur une
capacité d'effondrement RYTHMÉ (dynamique, temporelle). Bertrand a
confirmé qu'une mesure plus en amont mais toujours statique ne répond
pas non plus à la question.

Méthode : réutilise `run_adaptive_collapse` (déjà implémentée et validée
dans ce projet depuis les protocoles de superposition N-bassins,
2026-09-20) -- UNE vraie dynamique temporelle, rotation unitaire
(dispersion) en compétition avec un taux de collapse adaptatif
(`K0*R_cross(t)^gamma`, règle de Born). Pour chaque exemple de
validation, classé grammaire/concept (classify() CORRIGÉ : un token
`##xyz` -- fragment de continuation WordPiece -- est TOUJOURS classé
"concept", jamais "grammaire", cf. contamination trouvée le 2026-10-04
sur `##on`), M trajectoires Monte-Carlo sont tirées depuis z0 (l'état
réel de la position masquée). Mesuré par catégorie :
  1. Taux de collapse (fraction de trajectoires effondrées dans la
     fenêtre DT_TOTAL, vs restées dispersées/"non-résolu").
  2. Temps avant collapse (t_elapsed au moment de l'effondrement, parmi
     les trajectoires effondrées).

PORTÉE: réplique `run_adaptive_collapse` avec capture du temps écoulé
  (la fonction originale ne retourne que l'état effondré ou None, pas le
  timing) -- même constantes (K0, GAMMA_EXPLOIT, ALPHA, DELTA, DT_MAX,
  DT_TOTAL) que le régime d'exploitation déjà validé ailleurs dans ce
  projet.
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

M_TRIALS = 100


def classify_fixed(word):
    """Corrige la contamination trouvée le 2026-10-04 (ex. '##on' classé
    à tort "grammaire" à cause de la préposition "on") : un fragment de
    continuation WordPiece n'est jamais un mot-fonction autonome."""
    if word.startswith("##"):
        return "concept"
    from diagnose_grammar_vs_concept import FUNCTION_WORDS
    return "grammaire" if word.lower() in FUNCTION_WORDS else "concept"


def run_adaptive_collapse_timed(eigvals, eigvecs, z0, T, generator, gamma):
    """Réplique `run_adaptive_collapse` (train_cross_attention_interface.py)
    en capturant le temps écoulé au moment du collapse -- la fonction
    originale ne retourne que l'état effondré/None, pas le timing."""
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
            return True, t_elapsed
    return False, t_elapsed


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

    dynamics_generator = torch.Generator().manual_seed(9191)
    stats = {"grammaire": {"collapsed": [], "times": []}, "concept": {"collapsed": [], "times": []}}
    counts = {"grammaire": 0, "concept": 0}

    for ex in val_cached:
        word = tokenizer.convert_ids_to_tokens([ex["label_id"]])[0]
        cat = classify_fixed(word)
        counts[cat] += 1
        for _ in range(M_TRIALS):
            collapsed, t_elapsed = run_adaptive_collapse_timed(
                ex["eigvals"], ex["eigvecs"], ex["z0"], ex["T"], dynamics_generator, GAMMA_EXPLOIT)
            stats[cat]["collapsed"].append(collapsed)
            if collapsed:
                stats[cat]["times"].append(t_elapsed)

    print(f"\nRépartition (corrigée) : grammaire={counts['grammaire']}  concept={counts['concept']}")
    print(f"M={M_TRIALS} trajectoires Monte-Carlo par exemple\n")

    rates, times_mean = {}, {}
    for cat in ("grammaire", "concept"):
        collapsed_t = torch.tensor(stats[cat]["collapsed"], dtype=torch.float32)
        rate = collapsed_t.mean().item()
        n_total = collapsed_t.shape[0]
        rates[cat] = (rate, n_total)
        if stats[cat]["times"]:
            times_t = torch.tensor(stats[cat]["times"])
            times_mean[cat] = (times_t.mean().item(), times_t.std().item(), times_t.shape[0])
            print(f"=== {cat} (n_exemples={counts[cat]}, n_trajectoires={n_total}) ===")
            print(f"  Taux de collapse : {rate:.4f}")
            print(f"  Temps avant collapse (parmi les effondrées) : moyenne={times_t.mean():.4f}  "
                  f"médiane={times_t.median():.4f}  std={times_t.std():.4f}  n={times_t.shape[0]}")
        else:
            print(f"=== {cat} : aucune trajectoire effondrée ===")

    # Test z pour le taux de collapse (proportions)
    p1, n1 = rates["grammaire"]
    p2, n2 = rates["concept"]
    p_pool = (p1 * n1 + p2 * n2) / (n1 + n2)
    se = (p_pool * (1 - p_pool) * (1 / n1 + 1 / n2)) ** 0.5
    z_rate = (p1 - p2) / se if se > 0 else float("nan")
    print(f"\n=== Comparaison ===")
    print(f"  Taux de collapse : grammaire={p1:.4f}  concept={p2:.4f}  écart={p1-p2:+.4f}  z={z_rate:.2f}")

    if "grammaire" in times_mean and "concept" in times_mean:
        m1, s1, k1 = times_mean["grammaire"]
        m2, s2, k2 = times_mean["concept"]
        se_t = (s1 ** 2 / k1 + s2 ** 2 / k2) ** 0.5
        z_time = (m1 - m2) / se_t if se_t > 0 else float("nan")
        print(f"  Temps avant collapse : grammaire={m1:.4f}  concept={m2:.4f}  écart={m1-m2:+.4f}  z={z_time:.2f}")


if __name__ == "__main__":
    main()
