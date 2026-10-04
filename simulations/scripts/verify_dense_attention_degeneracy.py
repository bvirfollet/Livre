"""Vérification (2026-09-30) — la dégénérescence du mode dominant
(93,27% de tokens quasi éteints, mesurée le 2026-09-30 avec
`build_layer_operators`, bloc-diagonal pur) se maintient-elle, s'atténue-t-elle,
ou disparaît-elle avec le nouveau générateur `build_dense_attention_generator`
(termes croisés inter-tokens réels) ?

Réutilise le squelette baseline déjà entraîné (bootstrap 150 phrases/20
epochs, identique à `spike_torus_embeddings.py`) et les mêmes 15 phrases
de diagnostic, pour une comparaison directe et appariée.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from transformers import BertModel, BertTokenizer

from run_order_effect_validation import D_MODEL, NUM_HEADS, build_layer_operators
from spike_torus_embeddings import N_BOOTSTRAP_SENTENCES, N_DIAGNOSTIC_SENTENCES, T_MAX_DIAGNOSTIC, build_backbone
from train_cross_attention_interface import dominant_mode_projection
from train_full_model_sst2 import bootstrap_distillation
from train_mlm_wikitext import load_wikitext_lines
from src.hopfield.equivalence import build_dense_attention_generator

BETA = 1.0 / (D_MODEL // NUM_HEADS) ** 0.5


def measure_degeneracy_dense(embeddings, layer0, tokenizer, sentences, label):
    print(f"\n=== Dégénérescence du mode dominant — {label} ===")
    all_norms = []
    n_multi_token = 0
    for sentence in sentences:
        enc = tokenizer(sentence, return_tensors="pt", truncation=True, max_length=64)
        T = enc["input_ids"].shape[1]
        if T > T_MAX_DIAGNOSTIC:
            continue
        with torch.no_grad():
            x_real, x_imag = embeddings(enc["input_ids"])
            q_r, q_i = layer0.attention.q_proj(x_real, x_imag)
            k_r, k_i = layer0.attention.k_proj(x_real, x_imag)

        # Q,K : (1, T, d) -> (T, d)
        q_real, q_imag = q_r[0], q_i[0]
        k_real, k_imag = k_r[0], k_i[0]
        w_att_dense = build_dense_attention_generator(q_real, q_imag, k_real, k_imag, beta=BETA)

        _, w_ffn = build_layer_operators(layer0, x_real, x_imag)
        w_total = w_att_dense + w_ffn

        eigvals, eigvecs = torch.linalg.eigh(w_total)
        z0 = torch.complex(x_real[0], x_imag[0]).reshape(-1).to(torch.complex64)
        z0 = z0 / z0.norm()
        z_final = dominant_mode_projection(eigvecs, z0)
        mem = z_final.reshape(T, D_MODEL)
        norms = mem.norm(dim=-1)
        all_norms.extend(norms.tolist())
        if (norms > 0.05).sum().item() > 1:
            n_multi_token += 1

    norms_t = torch.tensor(all_norms)
    n = len(norms_t)
    frac_near_zero = (norms_t < 0.05).float().mean().item()
    print(f"{n} tokens analysés sur {len(sentences)} phrases")
    print(f"Norme par token : min={norms_t.min():.4f} max={norms_t.max():.4f} "
          f"moyenne={norms_t.mean():.4f} médiane={norms_t.median():.4f}")
    print(f"Fraction de tokens quasi éteints (norme<0,05) : {frac_near_zero:.4f}")
    print(f"Phrases où le mode dominant a du signal sur >1 token : "
          f"{n_multi_token}/{len(sentences)}")
    return norms_t


def main() -> None:
    tokenizer = BertTokenizer.from_pretrained("prajjwal1/bert-tiny")
    teacher = BertModel.from_pretrained("prajjwal1/bert-tiny", attn_implementation="eager")
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    torch.manual_seed(1337)
    bootstrap_sentences = load_wikitext_lines(N_BOOTSTRAP_SENTENCES, offset=0)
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

    embeddings, model = build_backbone(tokenizer, teacher, use_torus=False)
    bootstrap_distillation(embeddings, model, teacher, tokenizer, bootstrap_sentences)
    measure_degeneracy_dense(embeddings, model.layers[0], tokenizer, diagnostic_sentences,
                              "W_att dense (termes croisés inter-tokens)")


if __name__ == "__main__":
    main()
