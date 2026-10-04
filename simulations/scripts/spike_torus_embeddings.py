"""Spike — tokenisation sur le tore de phase unitaire 𝕋^d (2026-09-30).

Hypothèse : la dégénérescence du mode dominant de W_total (médiane de
norme nulle par token, 87,3% des positions masquées à l'amplitude la
plus faible de leur phrase — cf. docs/DevPlan.md, spike interface fermé
le 2026-09-30) vient en partie de la géométrie actuelle des embeddings
de mots (dérivés d'un découpage/projection de poids réels, pas pensés
pour porter le sens en phase). Projeter chaque composante de chaque
embedding de mot sur le cercle unité (w_k[j] = w_k[j]/(|w_k[j]|+eps),
un phaseur pur par dimension, 𝕋^d) puis refaire le bootstrap (le
squelette gelé a été façonné autour de l'ancienne géométrie, on ne peut
pas juste rebrancher les nouveaux embeddings à froid) devrait réduire
cette dégénérescence.

Fausse si : après re-bootstrap, la distribution d'amplitude par token
dans le mode dominant reste comparable (médiane nulle, majorité de
tokens éteints).

Preuve minimale (spike, 2h max) : projection + re-bootstrap (même coût
que d'habitude, 150 phrases/20 epochs) + mesure directe de la
dégénérescence sur quelques phrases réelles, AVANT tout réentraînement
plus lourd (Phase 2 MLM complète, interface).
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from transformers import BertModel, BertTokenizer

from run_order_effect_validation import D_MODEL, MAX_POSITION, NORM_EPS, NUM_HEADS, NUM_LAYERS, D_FF, TYPE_VOCAB_SIZE, VOCAB_SIZE, build_layer_operators
from train_full_model_sst2 import IMAG_STD, bootstrap_distillation
from train_cross_attention_interface import dominant_mode_projection
from src.hermitian.embeddings import HermitianEmbeddings
from src.hermitian.layer import HermitianBertModel
from src.hermitian.norm import HermitianLayerNorm
from src.weights.projector import project_bert_embeddings, project_bert_model

N_BOOTSTRAP_SENTENCES = 150
N_DIAGNOSTIC_SENTENCES = 15
T_MAX_DIAGNOSTIC = 20
TORUS_EPS = 1e-6


def torus_project_(weight_real: torch.Tensor, weight_imag: torch.Tensor) -> None:
    """Projection sur 𝕋^d, en place : chaque composante individuelle
    devient un phaseur d'amplitude unitaire — PAS une normalisation du
    vecteur entier (qui donnerait la sphère S^{2d-1}, pas le tore)."""
    with torch.no_grad():
        modulus = torch.sqrt(weight_real**2 + weight_imag**2 + TORUS_EPS)
        weight_real.div_(modulus)
        weight_imag.div_(modulus)


def measure_degeneracy(embeddings, layer0, tokenizer, sentences, label):
    print(f"\n=== Dégénérescence du mode dominant — {label} ===")
    all_norms = []
    for sentence in sentences:
        enc = tokenizer(sentence, return_tensors="pt", truncation=True, max_length=64)
        T = enc["input_ids"].shape[1]
        if T > T_MAX_DIAGNOSTIC:
            continue
        with torch.no_grad():
            x_real, x_imag = embeddings(enc["input_ids"])
        w_att, w_ffn = build_layer_operators(layer0, x_real, x_imag)
        w_total = w_att + w_ffn
        eigvals, eigvecs = torch.linalg.eigh(w_total)
        z0 = torch.complex(x_real[0], x_imag[0]).reshape(-1).to(torch.complex64)
        z0 = z0 / z0.norm()
        z_final = dominant_mode_projection(eigvecs, z0)
        mem = z_final.reshape(T, D_MODEL)
        norms = mem.norm(dim=-1)
        all_norms.extend(norms.tolist())

    norms_t = torch.tensor(all_norms)
    n = len(norms_t)
    frac_near_zero = (norms_t < 0.05).float().mean().item()
    print(f"{n} tokens analysés sur {len(sentences)} phrases")
    print(f"Norme par token : min={norms_t.min():.4f} max={norms_t.max():.4f} "
          f"moyenne={norms_t.mean():.4f} médiane={norms_t.median():.4f}")
    print(f"Fraction de tokens quasi éteints (norme<0,05) : {frac_near_zero:.4f}")
    return norms_t


def build_backbone(tokenizer, teacher, use_torus: bool):
    embeddings = HermitianEmbeddings(
        vocab_size=VOCAB_SIZE, d_model=D_MODEL, max_position_embeddings=MAX_POSITION,
        type_vocab_size=TYPE_VOCAB_SIZE, norm_cls=HermitianLayerNorm, norm_eps=NORM_EPS,
    )
    model = HermitianBertModel(D_MODEL, NUM_HEADS, NUM_LAYERS, D_FF, norm_cls=HermitianLayerNorm, norm_eps=NORM_EPS)
    all_tokens = tokenizer.convert_ids_to_tokens(list(range(VOCAB_SIZE)))
    word_reserved_mask = torch.tensor(["unused" in t for t in all_tokens])
    project_bert_embeddings(
        embeddings, teacher.embeddings, imag_std=IMAG_STD,
        structured_position_init=True, structured_word_init=True, word_reserved_mask=word_reserved_mask,
    )
    project_bert_model(model, teacher, imag_std=IMAG_STD)

    if use_torus:
        torus_project_(embeddings.word_embeddings_real.weight.data, embeddings.word_embeddings_imag.weight.data)

    return embeddings, model


def main() -> None:
    tokenizer = BertTokenizer.from_pretrained("prajjwal1/bert-tiny")
    teacher = BertModel.from_pretrained("prajjwal1/bert-tiny", attn_implementation="eager")
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    torch.manual_seed(1337)
    from train_mlm_wikitext import load_wikitext_lines
    bootstrap_sentences = load_wikitext_lines(N_BOOTSTRAP_SENTENCES, offset=0)
    # Filtrage T<=20 explicite (rappel : ~6% des lignes WikiText qualifient,
    # cf. calibrate_interface_training.py) — un bloc de lignes consécutives
    # non filtré peut ne contenir aucune phrase valide.
    diagnostic_sentences = []
    scan_offset = 2000
    while len(diagnostic_sentences) < N_DIAGNOSTIC_SENTENCES:
        candidates = load_wikitext_lines(200, offset=scan_offset)
        if not candidates:
            break
        scan_offset += len(candidates)
        for line in candidates:
            if len(tokenizer(line, truncation=True, max_length=64)["input_ids"]) <= T_MAX_DIAGNOSTIC:
                diagnostic_sentences.append(line)
            if len(diagnostic_sentences) >= N_DIAGNOSTIC_SENTENCES:
                break
    print(f"{len(diagnostic_sentences)} phrases de diagnostic retenues (T<={T_MAX_DIAGNOSTIC}).")

    print("--- Squelette baseline (sans torus), pour référence ---")
    embeddings_base, model_base = build_backbone(tokenizer, teacher, use_torus=False)
    bootstrap_distillation(embeddings_base, model_base, teacher, tokenizer, bootstrap_sentences)
    measure_degeneracy(embeddings_base, model_base.layers[0], tokenizer, diagnostic_sentences, "baseline (sans torus)")

    print("\n\n--- Squelette avec projection torus sur les embeddings de mots ---")
    torch.manual_seed(1337)
    embeddings_torus, model_torus = build_backbone(tokenizer, teacher, use_torus=True)
    bootstrap_distillation(embeddings_torus, model_torus, teacher, tokenizer, bootstrap_sentences)
    measure_degeneracy(embeddings_torus, model_torus.layers[0], tokenizer, diagnostic_sentences, "avec torus")


if __name__ == "__main__":
    main()
