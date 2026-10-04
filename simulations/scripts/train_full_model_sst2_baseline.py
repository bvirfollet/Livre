"""Référence classique pour le protocole de comparaison pré-enregistré
(cf. docs/DevPlan.md, 2026-09-25) : `bert-tiny` non modifié, même tête de
classification, même budget (données, epochs, LR, découpage sonde puis
fine-tuning) que `train_full_model_sst2.py` — pour isoler ce qui revient
à l'architecture hermitienne de ce qui est un effet générique du
fine-tuning à ce budget.

Aucune phase de distillation ici (un modèle classique n'a pas besoin
d'être « traduit » vers lui-même).
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import BertModel, BertTokenizer

SEED = 1337
HEAD_SEED = 777  # même graine que train_full_model_sst2.py — découple l'init de la tête (cf. docs/DevPlan.md)
D_MODEL = 128

N_TRAIN_EXAMPLES = 1200
N_PROBE_EPOCHS = 3
N_FINETUNE_EPOCHS = 3
PROBE_LR = 1e-3
FINETUNE_LR = 1e-5


class ClassificationHead(nn.Module):
    def __init__(self, d_model: int, num_labels: int = 2):
        super().__init__()
        self.pooler = nn.Linear(d_model, d_model)
        self.classifier = nn.Linear(d_model, num_labels)

    def forward(self, cls_real: torch.Tensor) -> torch.Tensor:
        pooled = torch.tanh(self.pooler(cls_real))
        return self.classifier(pooled)


def forward_backbone(backbone, input_ids):
    return backbone(input_ids).last_hidden_state


def evaluate(backbone, head, examples):
    correct, total = 0, 0
    with torch.no_grad():
        for input_ids, label in examples:
            hidden = forward_backbone(backbone, input_ids)
            logits = head(hidden[:, 0, :])
            pred = logits.argmax(dim=-1).item()
            correct += int(pred == label)
            total += 1
    return correct / total


def train_head_only(backbone, head, examples, epochs, lr):
    for p in backbone.parameters():
        p.requires_grad_(False)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr)
    for epoch in range(epochs):
        total_loss, n = 0.0, 0
        for input_ids, label in examples:
            with torch.no_grad():
                hidden = forward_backbone(backbone, input_ids)
            optimizer.zero_grad()
            logits = head(hidden[:, 0, :])
            loss = F.cross_entropy(logits, torch.tensor([label]))
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n += 1
        print(f"  [sonde]     epoch {epoch}  loss={total_loss/n:.4f}")


def train_full_finetune(backbone, head, examples, epochs, lr):
    for p in backbone.parameters():
        p.requires_grad_(True)
    optimizer = torch.optim.AdamW(list(backbone.parameters()) + list(head.parameters()), lr=lr)
    for epoch in range(epochs):
        total_loss, n = 0.0, 0
        for input_ids, label in examples:
            optimizer.zero_grad()
            hidden = forward_backbone(backbone, input_ids)
            logits = head(hidden[:, 0, :])
            loss = F.cross_entropy(logits, torch.tensor([label]))
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n += 1
        print(f"  [fine-tune] epoch {epoch}  loss={total_loss/n:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save-checkpoint", type=str, default=None,
                         help="chemin où sauvegarder le squelette+tête entraînés (torch.save)")
    args = parser.parse_args()

    torch.manual_seed(SEED)

    tokenizer = BertTokenizer.from_pretrained("prajjwal1/bert-tiny")
    backbone = BertModel.from_pretrained("prajjwal1/bert-tiny", attn_implementation="eager")

    print("Chargement de SST-2...")
    sst2 = load_dataset("stanfordnlp/sst2")

    train_examples = [
        (tokenizer(sst2["train"][i]["sentence"], return_tensors="pt", truncation=True, max_length=64)["input_ids"],
         sst2["train"][i]["label"])
        for i in range(N_TRAIN_EXAMPLES)
    ]
    val_examples = [
        (tokenizer(ex["sentence"], return_tensors="pt", truncation=True, max_length=64)["input_ids"], ex["label"])
        for ex in sst2["validation"]
    ]
    print(f"{len(train_examples)} exemples d'entraînement, {len(val_examples)} de validation\n")

    torch.manual_seed(HEAD_SEED)
    head = ClassificationHead(D_MODEL)

    print("--- Phase 2 : sonde gelée (avant apprentissage fin) ---")
    train_head_only(backbone, head, train_examples, N_PROBE_EPOCHS, PROBE_LR)
    acc_before = evaluate(backbone, head, val_examples)
    print(f"Accuracy validation (sonde, squelette gelé) : {acc_before:.4f}\n")

    print("--- Phase 3 : fine-tuning complet (après apprentissage fin) ---")
    train_full_finetune(backbone, head, train_examples, N_FINETUNE_EPOCHS, FINETUNE_LR)
    acc_after = evaluate(backbone, head, val_examples)
    print(f"Accuracy validation (fine-tuning complet) : {acc_after:.4f}\n")

    print(f"Résumé : sonde gelée={acc_before:.4f}  ->  fine-tuning complet={acc_after:.4f}")

    if args.save_checkpoint:
        torch.save({"backbone": backbone.state_dict(), "head": head.state_dict()}, args.save_checkpoint)
        print(f"Checkpoint sauvegardé : {args.save_checkpoint}")


if __name__ == "__main__":
    main()
