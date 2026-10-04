"""Exploration — détecteur d'incohérence via BERT-H (2026-09-27, v2).

Reprise après un premier passage (v1) qui ne confirmait pas la
prédiction de la contribution Gémini/Bertrand (`C_norm` et `R_max`
allaient dans des sens incohérents, aucun saut ne se déclenchait jamais).
Trois corrections proposées en retour, appliquées ici :

1. Paires `S+`/`S-` à longueur de tokens égale (substitution du mot
   critique, pas ajout d'une clause) — corrige le confondant de longueur
   identifié en v1.
2. Échelle de `R` : calculée par la contribution comme moyenne des `R_t`
   intra-token (sur les `d` dimensions de CHAQUE token, puis moyennée sur
   `T`). **Point de désaccord, testé empiriquement ici plutôt que
   tranché a priori** : cette formule mesure la cohérence interne de
   chaque token, pas la cohérence ENTRE tokens — or c'est justement une
   relation inter-positions (contradiction entre deux propositions) qu'on
   cherche à détecter. Alternative proposée et testée en parallèle :
   `R` calculée PAR DIMENSION à travers les `T` tokens (traite les tokens
   comme les oscillateurs de Kuramoto, plus fidèle à la formule d'origine
   et à ce qu'on veut détecter), puis moyennée sur les dimensions.
3. Le commutateur `[W_att,W_ffn]` est bloc-diagonal par token (déjà
   documenté le 2026-09-26) — il ne peut structurellement pas voir une
   contradiction entre deux positions temporelles distinctes. Ajout de
   l'entropie de la matrice de Gram inter-tokens
   `ρ=XX†/Tr(XX†)` (`X∈C^{T×d}`) — piste notée dans ce projet dès le
   2026-09-22 (`ρ_liens`) mais jamais implémentée avant ce script.

Statut : toujours exploratoire — quelques paires, pas de seuil
pré-enregistré.
"""

import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from transformers import BertTokenizer

from run_order_effect_validation import D_MODEL, D_FF, MAX_POSITION, NORM_EPS, NUM_HEADS, NUM_LAYERS, TYPE_VOCAB_SIZE, VOCAB_SIZE, build_layer_operators
from src.hermitian.embeddings import HermitianEmbeddings
from src.hermitian.layer import HermitianBertModel
from src.hermitian.norm import HermitianLayerNorm

PAIRS = [
    ("The witness said the car was bright red and shiny.",
     "The witness said the car was bright red and dark."),
    ("Alice is in Paris right now, near the Eiffel Tower.",
     "Alice is in Paris right now, near the tall Big Ben."),  # 16 vs 15 tokens, écart résiduel signalé
    ("The morning was calm and the sea was calm too.",
     "The morning was calm and the sea was rough too."),
]


def order_parameter(z):
    return z.sum().abs().item() / z.abs().sum().item()


def r_flat(z_tokens):
    """v1 : sur le vecteur T*d aplati en un bloc."""
    return order_parameter(z_tokens.reshape(-1))


def r_intra_token_mean(z_tokens):
    """Correction proposée (Gémini/Bertrand) : R par token (sur ses d
    dimensions propres), moyenné sur T. Mesure la cohérence interne de
    chaque token."""
    return torch.tensor([order_parameter(z_tokens[t]) for t in range(z_tokens.shape[0])]).mean().item()


def r_cross_token_mean(z_tokens):
    """Alternative proposée ici : R par dimension, À TRAVERS les T
    tokens (les tokens comme oscillateurs), moyenné sur d. Mesure la
    cohérence ENTRE tokens."""
    T, d = z_tokens.shape
    return torch.tensor([order_parameter(z_tokens[:, k]) for k in range(d)]).mean().item()


def gram_entropy(z_tokens):
    """Entropie de la matrice de Gram inter-tokens rho=XX^dagger/Tr(XX^dagger)
    (piste notée le 2026-09-22, jamais implémentée avant ce script)."""
    rho = z_tokens @ z_tokens.conj().T
    rho = rho / rho.diagonal().real.sum()
    eigvals = torch.linalg.eigvalsh(rho).clamp(min=1e-12)
    return -(eigvals * eigvals.log()).sum().item()


def commutator_norm(w_att, w_ffn):
    comm = w_att @ w_ffn - w_ffn @ w_att
    return comm.norm().item() / (w_att.norm().item() * w_ffn.norm().item())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    tokenizer = BertTokenizer.from_pretrained("prajjwal1/bert-tiny")
    embeddings = HermitianEmbeddings(
        vocab_size=VOCAB_SIZE, d_model=D_MODEL, max_position_embeddings=MAX_POSITION,
        type_vocab_size=TYPE_VOCAB_SIZE, norm_cls=HermitianLayerNorm, norm_eps=NORM_EPS,
    )
    model = HermitianBertModel(D_MODEL, NUM_HEADS, NUM_LAYERS, D_FF, norm_cls=HermitianLayerNorm, norm_eps=NORM_EPS)
    embeddings.load_state_dict(checkpoint["embeddings"])
    model.load_state_dict(checkpoint["model"])
    embeddings.eval()
    model.eval()
    layer0 = model.layers[0]

    def report(stage_label, z_tokens, c_norm=None):
        c_str = f"{c_norm:>8.4f}" if c_norm is not None else f"{'':>8}"
        print(f"{stage_label:>10}  {c_str}  {r_flat(z_tokens):>8.4f}  "
              f"{r_intra_token_mean(z_tokens):>8.4f}  {r_cross_token_mean(z_tokens):>8.4f}  "
              f"{gram_entropy(z_tokens):>8.4f}")

    print(f"{'stage':>10}  {'C_norm':>8}  {'R_flat':>8}  {'R_intra':>8}  {'R_cross':>8}  {'S_gram':>8}")
    for s_plus, s_minus in PAIRS:
        print(f"\n== \"{s_plus}\" vs \"{s_minus}\" ==")
        for label, sentence in [("S+", s_plus), ("S-", s_minus)]:
            enc = tokenizer(sentence, return_tensors="pt")
            with torch.no_grad():
                x_real, x_imag = embeddings(enc["input_ids"])
                attn_real, attn_imag, _ = layer0.attention(x_real, x_imag)
                post_real, post_imag = layer0.attention_norm(x_real + attn_real, x_imag + attn_imag)

            w_att, w_ffn = build_layer_operators(layer0, x_real, x_imag)
            c_norm = commutator_norm(w_att, w_ffn)

            z_embed = torch.complex(x_real[0], x_imag[0]).to(torch.complex64)
            z_post_attn = torch.complex(post_real[0], post_imag[0]).to(torch.complex64)

            report(f"{label} embed", z_embed, c_norm)
            report(f"{label} +attn", z_post_attn)


if __name__ == "__main__":
    main()
