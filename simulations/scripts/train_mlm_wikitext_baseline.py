"""Référence classique pour la Phase 2 (MLM/WikiText-2) — `bert-tiny`
via `BertForMaskedLM` (tête MLM déjà pré-entraînée par HuggingFace,
fine-tunée ici sur le même sous-ensemble WikiText-2 et le même masquage
que `train_mlm_wikitext.py`, pour isoler l'effet de l'architecture
hermitienne de celui du fine-tuning générique — même logique que
`train_full_model_sst2_baseline.py` pour SST-2).

Aucune phase de distillation (un modèle classique n'a pas besoin d'être
« traduit » vers lui-même) ni de phase sonde séparée : la tête `cls.*`
est déjà pré-entraînée et partiellement liée aux embeddings
(`decoder.weight` = `word_embeddings.weight`, tying HuggingFace standard)
— geler le squelette pour une « sonde » figerait aussi une partie de la
tête, ce qui casserait la comparaison structurelle avec l'hermitien
(sonde=tête neuve seule). Fine-tuning complet direct, seul point de
comparaison retenu.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F
from transformers import BertForMaskedLM, BertTokenizer

from train_mlm_wikitext import (
    SEED, MASK_SEED, N_BOOTSTRAP_SENTENCES, N_TRAIN_LINES, N_VAL_LINES,
    N_FINETUNE_EPOCHS, FINETUNE_LR, load_wikitext_lines, mask_tokens,
)

FINETUNE_EPOCHS_CLASSICAL = N_FINETUNE_EPOCHS


def evaluate(model, examples):
    total_correct, total_masked = 0, 0
    with torch.no_grad():
        for input_ids, labels in examples:
            logits = model(input_ids).logits
            preds = logits.argmax(dim=-1)
            mask = labels != -100
            total_correct += (preds[mask] == labels[mask]).sum().item()
            total_masked += mask.sum().item()
    return total_correct / total_masked if total_masked > 0 else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save-checkpoint", type=str, default=None)
    args = parser.parse_args()

    torch.manual_seed(SEED)
    tokenizer = BertTokenizer.from_pretrained("prajjwal1/bert-tiny")
    model = BertForMaskedLM.from_pretrained("prajjwal1/bert-tiny", attn_implementation="eager")

    print("Chargement de WikiText-2...")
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

    acc_before = evaluate(model, val_examples)
    print(f"Accuracy top-1 validation (avant fine-tuning, tête HF pré-entraînée) : {acc_before:.4f}\n")

    print("--- Fine-tuning complet (référence classique) ---")
    optimizer = torch.optim.AdamW(model.parameters(), lr=FINETUNE_LR)
    for epoch in range(FINETUNE_EPOCHS_CLASSICAL):
        total_loss, n = 0.0, 0
        for input_ids, labels in train_examples:
            optimizer.zero_grad()
            logits = model(input_ids).logits
            loss = F.cross_entropy(logits.view(-1, logits.shape[-1]), labels.view(-1), ignore_index=-100)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n += 1
        print(f"  [fine-tune] epoch {epoch}  loss={total_loss/n:.4f}")
    acc_after = evaluate(model, val_examples)
    print(f"Accuracy top-1 validation (fine-tuning complet) : {acc_after:.4f}\n")

    print(f"Résumé : avant={acc_before:.4f}  ->  fine-tuning complet={acc_after:.4f}")

    if args.save_checkpoint:
        torch.save({"model": model.state_dict()}, args.save_checkpoint)
        print(f"Checkpoint sauvegardé : {args.save_checkpoint}")


if __name__ == "__main__":
    main()
