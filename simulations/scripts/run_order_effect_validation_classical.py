"""Référence classique pour `run_order_effect_validation.py` (2026-09-26,
point 2 de la discussion avec Bertrand) : le même test d'effet d'ordre
opérationnel, construit sur `bert-tiny` classique (réel, non modifié) —
`k_proj`/`fc1` remplacés par `key`/`intermediate.dense` de
`BertSelfAttention`/`BertLayer`. Toutes les quantités restent réelles
(pas de partie imaginaire) ; les projecteurs sont orthogonaux réels
(symétriques), le même calcul exact `P(A puis B)=‖Π_BΠ_Az‖²` s'applique
sans changement — la non-commutativité de deux projecteurs réels
distincts est un fait général, pas propre au cas complexe.

Mêmes 8 phrases que `run_order_effect_validation.py`, pour comparaison
directe des deux magnitudes d'écart.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from datasets import load_dataset
from transformers import BertModel, BertTokenizer

N_SENTENCES = 8


def build_layer_operators_real(layer, hidden_states):
    with torch.no_grad():
        k = layer.attention.self.key(hidden_states)[0]  # (T, d_model), réel
    T, d_model = k.shape
    embed_dim = T * d_model

    w_att = torch.zeros(embed_dim, embed_dim)
    for t in range(T):
        kt = k[t]
        w_att[t * d_model:(t + 1) * d_model, t * d_model:(t + 1) * d_model] = torch.outer(kt, kt)

    w1 = layer.intermediate.dense.weight.detach()  # (d_ff, d_model)
    block_ffn = w1.T @ w1
    w_ffn = torch.zeros(embed_dim, embed_dim)
    for t in range(T):
        w_ffn[t * d_model:(t + 1) * d_model, t * d_model:(t + 1) * d_model] = block_ffn

    return w_att, w_ffn


def median_split_projector(eigvecs: torch.Tensor) -> torch.Tensor:
    dim = eigvecs.shape[0]
    top_half = eigvecs[:, dim // 2:]
    return top_half @ top_half.T


def order_effect_probabilities(z0, proj_a, proj_b):
    completeness = (proj_a @ z0).norm() ** 2 + ((torch.eye(len(z0)) - proj_a) @ z0).norm() ** 2
    p_a_then_b = (proj_b @ proj_a @ z0).norm().item() ** 2
    p_b_then_a = (proj_a @ proj_b @ z0).norm().item() ** 2
    return p_a_then_b, p_b_then_a, completeness.item()


def main() -> None:
    tokenizer = BertTokenizer.from_pretrained("prajjwal1/bert-tiny")
    model = BertModel.from_pretrained("prajjwal1/bert-tiny", attn_implementation="eager")
    model.eval()

    print("Chargement de quelques phrases SST-2...")
    sst2 = load_dataset("stanfordnlp/sst2")
    sentences = [sst2["validation"][i]["sentence"] for i in range(N_SENTENCES)]

    layer0 = model.encoder.layer[0]
    print(f"\n{'phrase':>40}  {'P(A→B)':>8}  {'P(B→A)':>8}  {'écart':>8}  {'complétude A':>13}")
    ecarts = []
    for sentence in sentences:
        enc = tokenizer(sentence, return_tensors="pt")
        input_ids = enc["input_ids"]
        with torch.no_grad():
            hidden_states = model.embeddings(input_ids)

        w_att, w_ffn = build_layer_operators_real(layer0, hidden_states)
        _, eigvecs_att = torch.linalg.eigh(w_att)
        _, eigvecs_ffn = torch.linalg.eigh(w_ffn)
        proj_a = median_split_projector(eigvecs_att)
        proj_b = median_split_projector(eigvecs_ffn)

        z0 = hidden_states[0].reshape(-1)
        z0 = z0 / z0.norm()

        p_ab, p_ba, completeness = order_effect_probabilities(z0, proj_a, proj_b)
        ecart = abs(p_ab - p_ba)
        ecarts.append(ecart)
        label = sentence[:38] + ".." if len(sentence) > 40 else sentence
        print(f"{label:>40}  {p_ab:>8.4f}  {p_ba:>8.4f}  {ecart:>8.4f}  {completeness:>13.6f}")

    print(f"\nÉcart moyen |P(A→B)-P(B→A)| sur {len(sentences)} phrases : "
          f"{sum(ecarts)/len(ecarts):.4f}  (min={min(ecarts):.4f}, max={max(ecarts):.4f})")


if __name__ == "__main__":
    main()
