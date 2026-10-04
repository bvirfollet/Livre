"""Phase 1 — sondes interactives comparatives BERT-H vs bert-tiny classique
(cf. docs/design_bert_h_conversationnel_comparatif_2026-09-27.md).

Boucle CLI : tape une phrase, les deux modèles l'encodent en parallèle.
Affiche, côte à côte : classification de sentiment (SST-2) + confiance,
et — spécifique à BERT-H — l'écart d'ordre non-commutatif ΔP(K_ana=1,0)
et le paramètre d'ordre de Kuramoto R(ψ) sur la sortie finale (recommandé
par la contribution Gémini du 2026-09-27, Phase 1).

Aucun entraînement ici — charge les checkpoints déjà entraînés
(`trained_backbone_2026-09-25.pt` pour l'hermitien,
`trained_backbone_classical_2026-09-27.pt` pour le classique, même seed,
même budget, cf. docs/DevPlan.md).
"""

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn as nn
from transformers import BertForMaskedLM, BertModel, BertTokenizer

from run_order_effect_validation import (
    D_MODEL, D_FF, MAX_POSITION, NORM_EPS, NUM_HEADS, NUM_LAYERS, TYPE_VOCAB_SIZE, VOCAB_SIZE,
    build_layer_operators, dominant_eigenvector_projector, shared_ffn_attractor_projector,
)
from run_order_effect_kana_sweep import relax_and_measure_batched
from train_mlm_wikitext import MLMHead
from src.hermitian.embeddings import HermitianEmbeddings
from src.hermitian.layer import HermitianBertModel
from src.hermitian.norm import HermitianLayerNorm

HERMITIAN_CHECKPOINT = "docs/results/trained_backbone_bichannel_2026-09-27.pt"
CLASSICAL_CHECKPOINT = "docs/results/trained_backbone_classical_2026-09-27.pt"
HERMITIAN_MLM_CHECKPOINT = "docs/results/trained_mlm_bichannel_2026-09-27.pt"
CLASSICAL_MLM_CHECKPOINT = "docs/results/trained_mlm_classical_2026-09-27.pt"
TOP_K = 5
K_ANA_PROBE = 1.0
DT_TAU_RELAX, N_SUBSTEPS_RELAX, M_TRAJECTORIES = 2.0, 40, 200
SEED = 1234
LABELS = ["négatif", "positif"]


class HermitianClassificationHead(nn.Module):
    """Bicanale (`z_real⊕z_imag`) — cf. `trained_backbone_bichannel_2026-09-27.pt`,
    ré-entraîné le 2026-09-27 pour remplacer le premier checkpoint non
    bicanal, non comparable au classique."""
    def __init__(self, d_model, num_labels=2):
        super().__init__()
        self.pooler = nn.Linear(d_model * 2, d_model)
        self.classifier = nn.Linear(d_model, num_labels)

    def forward(self, cls_real, cls_imag):
        feat = torch.cat([cls_real, cls_imag], dim=-1)
        pooled = torch.tanh(self.pooler(feat))
        return self.classifier(pooled)


class ClassicalClassificationHead(nn.Module):
    def __init__(self, d_model, num_labels=2):
        super().__init__()
        self.pooler = nn.Linear(d_model, d_model)
        self.classifier = nn.Linear(d_model, num_labels)

    def forward(self, cls_real):
        pooled = torch.tanh(self.pooler(cls_real))
        return self.classifier(pooled)


def order_parameter(z):
    return z.sum().abs().item() / z.abs().sum().item()


def load_hermitian():
    checkpoint = torch.load(HERMITIAN_CHECKPOINT, map_location="cpu")
    embeddings = HermitianEmbeddings(
        vocab_size=VOCAB_SIZE, d_model=D_MODEL, max_position_embeddings=MAX_POSITION,
        type_vocab_size=TYPE_VOCAB_SIZE, norm_cls=HermitianLayerNorm, norm_eps=NORM_EPS,
    )
    model = HermitianBertModel(D_MODEL, NUM_HEADS, NUM_LAYERS, D_FF, norm_cls=HermitianLayerNorm, norm_eps=NORM_EPS)
    head = HermitianClassificationHead(D_MODEL)
    embeddings.load_state_dict(checkpoint["embeddings"])
    model.load_state_dict(checkpoint["model"])
    head.load_state_dict(checkpoint["head"])
    embeddings.eval(); model.eval(); head.eval()
    return embeddings, model, head


def load_classical():
    checkpoint = torch.load(CLASSICAL_CHECKPOINT, map_location="cpu")
    backbone = BertModel.from_pretrained("prajjwal1/bert-tiny", attn_implementation="eager")
    head = ClassicalClassificationHead(D_MODEL)
    backbone.load_state_dict(checkpoint["backbone"])
    head.load_state_dict(checkpoint["head"])
    backbone.eval(); head.eval()
    return backbone, head


def load_hermitian_mlm():
    checkpoint = torch.load(HERMITIAN_MLM_CHECKPOINT, map_location="cpu")
    embeddings = HermitianEmbeddings(
        vocab_size=VOCAB_SIZE, d_model=D_MODEL, max_position_embeddings=MAX_POSITION,
        type_vocab_size=TYPE_VOCAB_SIZE, norm_cls=HermitianLayerNorm, norm_eps=NORM_EPS,
    )
    model = HermitianBertModel(D_MODEL, NUM_HEADS, NUM_LAYERS, D_FF, norm_cls=HermitianLayerNorm, norm_eps=NORM_EPS)
    head = MLMHead(D_MODEL, VOCAB_SIZE, bichannel=True)
    embeddings.load_state_dict(checkpoint["embeddings"])
    model.load_state_dict(checkpoint["model"])
    head.load_state_dict(checkpoint["head"])
    embeddings.eval(); model.eval(); head.eval()
    return embeddings, model, head


def load_classical_mlm():
    checkpoint = torch.load(CLASSICAL_MLM_CHECKPOINT, map_location="cpu")
    model = BertForMaskedLM.from_pretrained("prajjwal1/bert-tiny", attn_implementation="eager")
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


def complete_mlm_hermitian(embeddings, model, head, input_ids, mask_pos):
    with torch.no_grad():
        x_real, x_imag = embeddings(input_ids)
        out_real, out_imag = model(x_real, x_imag)
        logits = head(out_real[:, mask_pos, :], out_imag[:, mask_pos, :])
        probs = torch.softmax(logits[0], dim=-1)
    top_probs, top_ids = probs.topk(TOP_K)
    return top_ids, top_probs, out_real, out_imag


def complete_mlm_classical(model, input_ids, mask_pos):
    with torch.no_grad():
        logits = model(input_ids).logits
        probs = torch.softmax(logits[0, mask_pos, :], dim=-1)
    return probs.topk(TOP_K)


def classify_hermitian(embeddings, model, head, input_ids):
    with torch.no_grad():
        x_real, x_imag = embeddings(input_ids)
        out_real, out_imag = model(x_real, x_imag)
        logits = head(out_real[:, 0, :], out_imag[:, 0, :])
        probs = torch.softmax(logits, dim=-1)[0]
    return probs, out_real, out_imag


def classify_classical(backbone, head, input_ids):
    with torch.no_grad():
        hidden = backbone(input_ids).last_hidden_state
        logits = head(hidden[:, 0, :])
        probs = torch.softmax(logits, dim=-1)[0]
    return probs


def delta_p_order_effect(layer0, x_real, x_imag, generator):
    """ΔP(K_ana=1,0) — réutilise le harnais du sweep déjà validé
    (spike du 2026-09-27), une seule valeur de K_ana pour l'usage CLI."""
    w_att, w_ffn = build_layer_operators(layer0, x_real, x_imag)
    w_total = w_att + w_ffn
    _, eigvecs_att = torch.linalg.eigh(w_att)
    eigvals_total, eigvecs_total = torch.linalg.eigh(w_total)
    proj_a = dominant_eigenvector_projector(eigvecs_att)
    num_tokens = x_real.shape[1]
    proj_b = shared_ffn_attractor_projector(w_ffn, num_tokens, D_MODEL)

    z0 = torch.complex(x_real[0], x_imag[0]).reshape(-1).to(torch.complex64)
    z0 = z0 / z0.norm()
    dt_small = DT_TAU_RELAX / N_SUBSTEPS_RELAX
    u_small = torch.linalg.matrix_exp(-1j * w_total * dt_small)

    state_a = proj_a @ z0
    state_b = proj_b @ z0
    mean_ab = relax_and_measure_batched(state_a, eigvecs_total, proj_b, K_ANA_PROBE, dt_small, N_SUBSTEPS_RELAX, u_small, M_TRAJECTORIES, generator)
    mean_ba = relax_and_measure_batched(state_b, eigvecs_total, proj_a, K_ANA_PROBE, dt_small, N_SUBSTEPS_RELAX, u_small, M_TRAJECTORIES, generator)
    return abs(mean_ab - mean_ba)


def run_mlm_turn(sentence, tokenizer, h_mlm, c_mlm_model, generator):
    h_embeddings, h_model, h_head = h_mlm
    enc = tokenizer(sentence, return_tensors="pt")
    input_ids = enc["input_ids"]
    mask_positions = (input_ids[0] == tokenizer.mask_token_id).nonzero(as_tuple=True)[0]
    if len(mask_positions) == 0:
        print("  (aucun [MASK] trouvé dans la phrase)\n")
        return
    mask_pos = mask_positions[0].item()

    h_ids, h_probs, out_real, out_imag = complete_mlm_hermitian(h_embeddings, h_model, h_head, input_ids, mask_pos)
    c_probs_top, c_ids = complete_mlm_classical(c_mlm_model, input_ids, mask_pos)

    h_tokens = tokenizer.convert_ids_to_tokens(h_ids.tolist())
    c_tokens = tokenizer.convert_ids_to_tokens(c_ids.tolist())

    z_final = torch.complex(out_real[0], out_imag[0]).to(torch.complex64).reshape(-1)
    r_psi = order_parameter(z_final)
    layer0 = h_model.layers[0]
    x_real, x_imag = h_embeddings(input_ids)
    delta_p = delta_p_order_effect(layer0, x_real, x_imag, generator)

    print(f"  BERT-H top-{TOP_K}    : " + ", ".join(f"{t} ({p:.3f})" for t, p in zip(h_tokens, h_probs.tolist())))
    print(f"  bert-tiny top-{TOP_K} : " + ", ".join(f"{t} ({p:.3f})" for t, p in zip(c_tokens, c_probs_top.tolist())))
    print(f"  ΔP(K_ana=1,0)={delta_p:.4e}   R(ψ)={r_psi:.4f}")
    print()


def run_classification_turn(sentence, tokenizer, h_cls, c_cls, generator):
    h_embeddings, h_model, h_head = h_cls
    c_backbone, c_head = c_cls
    enc = tokenizer(sentence, return_tensors="pt")
    input_ids = enc["input_ids"]

    h_probs, out_real, out_imag = classify_hermitian(h_embeddings, h_model, h_head, input_ids)
    c_probs = classify_classical(c_backbone, c_head, input_ids)

    h_pred = h_probs.argmax().item()
    c_pred = c_probs.argmax().item()

    z_final = torch.complex(out_real[0], out_imag[0]).to(torch.complex64).reshape(-1)
    r_psi = order_parameter(z_final)

    layer0 = h_model.layers[0]
    x_real, x_imag = h_embeddings(input_ids)
    delta_p = delta_p_order_effect(layer0, x_real, x_imag, generator)

    print(f"  BERT-H     : {LABELS[h_pred]:>8}  (confiance {h_probs[h_pred]:.3f})   "
          f"ΔP(K_ana=1,0)={delta_p:.4e}   R(ψ)={r_psi:.4f}")
    print(f"  bert-tiny  : {LABELS[c_pred]:>8}  (confiance {c_probs[c_pred]:.3f})")
    print()


def main() -> None:
    print("Chargement des modèles (classification + MLM, hermitien + classique)...")
    h_cls = load_hermitian()
    c_cls = load_classical()
    h_mlm = load_hermitian_mlm()
    c_mlm_model = load_classical_mlm()
    tokenizer = BertTokenizer.from_pretrained("prajjwal1/bert-tiny")
    generator = torch.Generator().manual_seed(SEED)

    print("Prêt. Tape une phrase (anglais, vocabulaire SST-2/WikiText) pour la "
          "classification de sentiment, ou une phrase contenant [MASK] pour la "
          "complétion masquée. Ctrl-D/Ctrl-C pour quitter.\n")
    while True:
        try:
            sentence = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not sentence:
            continue

        if tokenizer.mask_token in sentence:
            run_mlm_turn(sentence, tokenizer, h_mlm, c_mlm_model, generator)
        else:
            run_classification_turn(sentence, tokenizer, h_cls, c_cls, generator)


if __name__ == "__main__":
    main()
