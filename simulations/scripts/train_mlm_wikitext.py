"""Phase 2 — complétion masquée (MLM) sur WikiText-2, BERT-H bicanal.

Suite de `train_full_model_sst2.py` (cf. `docs/design_bert_h_conversationnel_comparatif_2026-09-27.md`,
retour Gémini du 2026-09-27) : SST-2 (phrases courtes de critiques de
films) est trop étroit pour que les complétions masquées aient du relief
sémantique — corpus remplacé par un sous-ensemble de WikiText-2.

Protocole, identique dans l'esprit à `train_full_model_sst2.py` :
  1. Bootstrap/distillation (mode 1, mimétisme) — réutilise
     `bootstrap_distillation` telle quelle, sur des phrases WikiText-2.
  2. Sonde gelée : squelette distillé figé, seule la tête MLM fraîche
     est entraînée.
  3. Fine-tuning complet : squelette dégelé.

**Tête MLM bicanale** (correction du 2026-09-27, cf. `docs/DevPlan.md`) :
lit `z_real⊕z_imag` du token masqué, pas seulement `Re(z)` — reproduire
l'angle mort déjà corrigé pour la tête de classification SST-2 (le canal
imaginaire doit recevoir un signal de tâche direct).

Masquage BERT standard (15% des tokens non spéciaux ; 80% -> [MASK],
10% -> token aléatoire, 10% -> inchangé) — mêmes positions masquées
gelées une fois pour toutes par phrase (seed dédié), pour que la
comparaison hermitien/classique porte sur le même masquage.
"""

import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import BertForMaskedLM, BertModel, BertTokenizer

from src.hermitian.embeddings import HermitianEmbeddings
from src.hermitian.layer import HermitianBertModel
from src.hermitian.norm import HermitianLayerNorm
from src.weights.projector import project_bert_embeddings, project_bert_model
from train_full_model_sst2 import D_MODEL, D_FF, NUM_HEADS, NUM_LAYERS, NORM_EPS, IMAG_STD, bootstrap_distillation

SEED = 1337
HEAD_SEED = 777
MASK_SEED = 4747  # dédié : figer les positions masquées, indépendant de tout autre tirage

N_BOOTSTRAP_SENTENCES = 150
N_TRAIN_LINES = 1000
WORD_PHASE_SCHEME = "independent"  # v20b (2026-10-03) : "additive" (zero corruption) gardait z_imag colineaire a w_BERT (une seule phase globale par mot, cf. objection de Bertrand -- aucune structure interne multi-harmonique possible). "independent" reutilise la meme decomposition spectrale du graphe k-NN pour donner a z_imag une direction par mot quasi-orthogonale a w_BERT (|cos| moyen mesure = 0.068, cf. scripts/audits/test_spectral_direction.py), tout en gardant z_real=w_BERT intact (zero corruption).
WORD_THETA_MAX = math.pi / 2  # v20b : 90deg, ratio imag/reel ~39% mesure, toujours 0% de corruption du canal reel
N_VAL_LINES = 200
N_PROBE_EPOCHS = 3
N_FINETUNE_EPOCHS = 3
PROBE_LR = 1e-3
FINETUNE_LR = 1e-5
MLM_PROBABILITY = 0.15


class MLMHead(nn.Module):
    def __init__(self, d_model: int, vocab_size: int, bichannel: bool = True):
        super().__init__()
        self.bichannel = bichannel
        in_dim = d_model * 2 if bichannel else d_model
        self.transform = nn.Linear(in_dim, d_model)
        self.layer_norm = nn.LayerNorm(d_model)
        self.decoder = nn.Linear(d_model, vocab_size)

    def forward(self, out_real: torch.Tensor, out_imag: torch.Tensor = None) -> torch.Tensor:
        if self.bichannel:
            assert out_imag is not None
            feat = torch.cat([out_real, out_imag], dim=-1)
        else:
            feat = out_real
        h = self.layer_norm(F.gelu(self.transform(feat)))
        return self.decoder(h)


def load_wikitext_lines(n_lines, offset=0, dataset_config="wikitext-2-raw-v1"):
    ds = load_dataset("Salesforce/wikitext", dataset_config)["train"]
    lines = []
    for ex in ds:
        text = ex["text"].strip()
        if len(text) < 20 or text.startswith("="):  # écarte lignes vides/titres de section
            continue
        lines.append(text)
        if len(lines) >= offset + n_lines:
            break
    return lines[offset:offset + n_lines]


def mask_tokens(input_ids, tokenizer, generator):
    """Masquage BERT standard, positions figées par le `generator` fourni
    (même pour hermitien/classique si même graine)."""
    labels = input_ids.clone()
    special_mask = torch.zeros_like(input_ids, dtype=torch.bool)
    special_mask[:, 0] = True  # [CLS]
    special_mask[:, -1] = True  # [SEP]

    prob_matrix = torch.full(input_ids.shape, MLM_PROBABILITY)
    prob_matrix.masked_fill_(special_mask, 0.0)
    masked = torch.bernoulli(prob_matrix, generator=generator).bool()

    # Bug trouvé le 2026-09-27 (loss=nan dès l'epoch 0) : sur une phrase
    # courte, le tirage Bernoulli peut ne sélectionner AUCUN token (proba
    # non négligeable, ex. ~20% pour 10 tokens réels à p=0.15) — labels
    # alors entièrement -100, `F.cross_entropy` renvoie nan (0/0), et le
    # nan se propage aux paramètres dès le premier pas de gradient.
    # Correctif : forcer au moins un token masqué par phrase.
    eligible = ~special_mask
    for row in range(masked.shape[0]):
        if not masked[row].any():
            candidates = eligible[row].nonzero(as_tuple=True)[0]
            pick = candidates[torch.randint(len(candidates), (1,), generator=generator)]
            masked[row, pick] = True

    labels[~masked] = -100

    replace_mask = torch.bernoulli(torch.full(input_ids.shape, 0.8), generator=generator).bool() & masked
    input_ids = input_ids.clone()
    input_ids[replace_mask] = tokenizer.mask_token_id

    random_mask = torch.bernoulli(torch.full(input_ids.shape, 0.5), generator=generator).bool() & masked & ~replace_mask
    random_tokens = torch.randint(len(tokenizer), input_ids.shape, generator=generator)
    input_ids[random_mask] = random_tokens[random_mask]

    return input_ids, labels, masked


def evaluate(embeddings, model, head, examples):
    total_correct, total_masked = 0, 0
    with torch.no_grad():
        for input_ids, labels in examples:
            x_real, x_imag = embeddings(input_ids)
            out_real, out_imag = model(x_real, x_imag)
            logits = head(out_real, out_imag)
            preds = logits.argmax(dim=-1)
            mask = labels != -100
            total_correct += (preds[mask] == labels[mask]).sum().item()
            total_masked += mask.sum().item()
    return total_correct / total_masked if total_masked > 0 else float("nan")


def train_head_only(embeddings, model, head, examples, epochs, lr):
    for p in list(embeddings.parameters()) + list(model.parameters()):
        p.requires_grad_(False)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr)
    for epoch in range(epochs):
        total_loss, n = 0.0, 0
        for input_ids, labels in examples:
            with torch.no_grad():
                x_real, x_imag = embeddings(input_ids)
                out_real, out_imag = model(x_real, x_imag)
            optimizer.zero_grad()
            logits = head(out_real, out_imag)
            loss = F.cross_entropy(logits.view(-1, logits.shape[-1]), labels.view(-1), ignore_index=-100)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n += 1
        print(f"  [sonde]     epoch {epoch}  loss={total_loss/n:.4f}")


def train_full_finetune(embeddings, model, head, examples, epochs, lr):
    for p in list(embeddings.parameters()) + list(model.parameters()):
        p.requires_grad_(True)
    optimizer = torch.optim.AdamW(list(embeddings.parameters()) + list(model.parameters()) + list(head.parameters()), lr=lr)
    for epoch in range(epochs):
        total_loss, n = 0.0, 0
        for input_ids, labels in examples:
            optimizer.zero_grad()
            x_real, x_imag = embeddings(input_ids)
            out_real, out_imag = model(x_real, x_imag)
            logits = head(out_real, out_imag)
            loss = F.cross_entropy(logits.view(-1, logits.shape[-1]), labels.view(-1), ignore_index=-100)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n += 1
        print(f"  [fine-tune] epoch {epoch}  loss={total_loss/n:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save-checkpoint", type=str, default=None)
    args = parser.parse_args()

    torch.manual_seed(SEED)

    tokenizer = BertTokenizer.from_pretrained("prajjwal1/bert-tiny")
    teacher = BertModel.from_pretrained("prajjwal1/bert-tiny", attn_implementation="eager")
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    config = teacher.config

    embeddings = HermitianEmbeddings(
        vocab_size=config.vocab_size, d_model=D_MODEL, max_position_embeddings=config.max_position_embeddings,
        type_vocab_size=config.type_vocab_size, norm_cls=HermitianLayerNorm, norm_eps=NORM_EPS,
    )
    model = HermitianBertModel(D_MODEL, NUM_HEADS, NUM_LAYERS, D_FF, norm_cls=HermitianLayerNorm, norm_eps=NORM_EPS)
    all_tokens = tokenizer.convert_ids_to_tokens(list(range(config.vocab_size)))
    word_reserved_mask = torch.tensor(["unused" in t for t in all_tokens])
    project_bert_embeddings(
        embeddings, teacher.embeddings, imag_std=IMAG_STD,
        structured_position_init=True, structured_word_init=True, word_reserved_mask=word_reserved_mask,
        word_phase_scheme=WORD_PHASE_SCHEME, word_theta_max=WORD_THETA_MAX,
    )
    project_bert_model(model, teacher, imag_std=IMAG_STD)

    print("Chargement de WikiText-2...")
    bootstrap_sentences = load_wikitext_lines(N_BOOTSTRAP_SENTENCES, offset=0)
    bootstrap_distillation(embeddings, model, teacher, tokenizer, bootstrap_sentences)

    train_lines = load_wikitext_lines(N_TRAIN_LINES, offset=N_BOOTSTRAP_SENTENCES)
    val_lines = load_wikitext_lines(N_VAL_LINES, offset=N_BOOTSTRAP_SENTENCES + N_TRAIN_LINES)

    mask_generator = torch.Generator().manual_seed(MASK_SEED)
    train_examples = []
    for line in train_lines:
        enc = tokenizer(line, return_tensors="pt", truncation=True, max_length=64)
        input_ids, labels, _ = mask_tokens(enc["input_ids"], tokenizer, mask_generator)
        train_examples.append((input_ids, labels))
    val_examples = []
    for line in val_lines:
        enc = tokenizer(line, return_tensors="pt", truncation=True, max_length=64)
        input_ids, labels, _ = mask_tokens(enc["input_ids"], tokenizer, mask_generator)
        val_examples.append((input_ids, labels))
    print(f"{len(train_examples)} exemples d'entraînement MLM, {len(val_examples)} de validation\n")

    torch.manual_seed(HEAD_SEED)
    head = MLMHead(D_MODEL, config.vocab_size, bichannel=True)

    # Correctif (2026-09-27, complété après retour Gémini) : transférer
    # seulement `decoder` ne suffit pas — `transform`/`layer_norm` restés
    # au hasard injectent du bruit non structuré en amont, empêchant le
    # décodeur pré-entraîné de servir à quoi que ce soit (constaté :
    # accuracy quasi inchangée, 0,2169->0,2214, malgré le premier
    # correctif). Portage d'identité complet, même logique que
    # `project_bert_embeddings`/`project_bert_model` : moitié réelle de
    # `transform` = poids du maître, moitié imaginaire = bruit quasi nul
    # (`IMAG_STD`) — pour qu'`Im=0` reproduise exactement le
    # comportement du maître à l'initialisation, comme partout ailleurs
    # dans ce projet.
    mlm_teacher = BertForMaskedLM.from_pretrained("prajjwal1/bert-tiny", attn_implementation="eager")
    with torch.no_grad():
        head.decoder.weight.copy_(mlm_teacher.bert.embeddings.word_embeddings.weight)
        head.decoder.bias.copy_(mlm_teacher.cls.predictions.bias)

        teacher_transform = mlm_teacher.cls.predictions.transform
        head.transform.weight[:, :D_MODEL].copy_(teacher_transform.dense.weight)
        head.transform.weight[:, D_MODEL:].normal_(0.0, IMAG_STD)
        head.transform.bias.copy_(teacher_transform.dense.bias)
        head.layer_norm.weight.copy_(teacher_transform.LayerNorm.weight)
        head.layer_norm.bias.copy_(teacher_transform.LayerNorm.bias)
    del mlm_teacher

    print("--- Phase 2 : sonde gelée ---")
    train_head_only(embeddings, model, head, train_examples, N_PROBE_EPOCHS, PROBE_LR)
    acc_before = evaluate(embeddings, model, head, val_examples)
    print(f"Accuracy top-1 validation (sonde, squelette gelé) : {acc_before:.4f}\n")

    print("--- Phase 3 : fine-tuning complet ---")
    train_full_finetune(embeddings, model, head, train_examples, N_FINETUNE_EPOCHS, FINETUNE_LR)
    acc_after = evaluate(embeddings, model, head, val_examples)
    print(f"Accuracy top-1 validation (fine-tuning complet) : {acc_after:.4f}\n")

    print(f"Résumé : sonde gelée={acc_before:.4f}  ->  fine-tuning complet={acc_after:.4f}")

    if args.save_checkpoint:
        torch.save(
            {"embeddings": embeddings.state_dict(), "model": model.state_dict(), "head": head.state_dict()},
            args.save_checkpoint,
        )
        print(f"Checkpoint sauvegardé : {args.save_checkpoint}")


if __name__ == "__main__":
    main()
