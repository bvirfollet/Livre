"""Objectif recadré avec Bertrand le 2026-09-25 : la question n'est pas de
savoir si on peut imposer artificiellement `V=K`/`W₂=W₁ᵀ` (déjà répondu,
résultat « à côté », cf. `train_single_layer_distillation.py`) — la vraie
question est de savoir si un modèle **distillé** (bootstrap rapide par
mimétisme d'un petit maître, `bert-tiny`) peut ensuite recevoir un
**apprentissage fin réel** sur une tâche, et si ça apporte quelque chose
au-delà des limites du petit maître.

Portée : modèle complet (embeddings + 2 couches, config `bert-tiny`),
nécessaire dès qu'on évalue une vraie tâche (une couche isolée ne peut pas
être évaluée seule). Tâche : SST-2 (sentiment binaire, `datasets`).

Protocole en 3 phases :
  1. Bootstrap (mode 1, mimétisme) : portage + réentraînement léger pour
     stabiliser le bruit imaginaire (`imag_std=1e-2`) sur les vraies
     phrases du domaine (SST-2, non étiqueté à ce stade).
  2. Sonde gelée (« avant apprentissage fin ») : squelette distillé figé,
     seule une tête de classification fraîche est entraînée — mesure ce
     que la représentation distillée porte déjà.
  3. Fine-tuning (« après apprentissage fin ») : squelette dégelé,
     entraînement conjoint squelette+tête — mesure l'apport d'un
     ajustement fin réel.

Tête de classification : opère uniquement sur la partie réelle du token
[CLS] (cohérent avec la lecture Re=faits/Im=interprétation déjà actée
dans ce projet) — pooler dense+tanh, puis classifieur linéaire.

**Correctif du 2026-09-25 (second passage)** : le premier run de ce
script initialisait en réalité la partie imaginaire des embeddings
position/mot par du bruit gaussien non structuré — la construction
sinusoïdale de la position (`sinusoidal_position_imag_init`) était bien
codée mais silencieusement écrasée par `project_bert_embeddings`.
Activé via `structured_position_init=True`/`structured_word_init=True`
(cf. `src/weights/projector.py`).

**Troisième passage (2026-09-25)** : l'approximation PCA des mots
(`laplacian_phase_word_init`) diagnostiquée trop grossière — son premier
axe principal (7,3% de variance seulement) séparait surtout
« vocabulaire utilisé » de « tokens `[unusedNNN]`/scripts rares », pas
une vraie proximité sémantique. Remplacée par le vrai plongement
laplacien (`graph_laplacian_phase_word_init`, k plus proches voisins par
similarité cosinus + valeur propre de Fiedler du Laplacien normalisé du
graphe, tokens `[unusedNNN]` explicitement exclus via
`word_reserved_mask`) — `use_graph_laplacian=True` par défaut dans
`project_bert_embeddings`.

Statut : exploratoire, pas un protocole confirmatoire.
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

from src.hermitian.embeddings import HermitianEmbeddings
from src.hermitian.layer import HermitianBertModel
from src.hermitian.norm import HermitianLayerNorm
from src.hopfield.equivalence import hopfield_step
from src.weights.projector import project_bert_embeddings, project_bert_model

SEED = 1337
HEAD_SEED = 777  # graine dédiée, indépendante du chemin d'init des embeddings (cf. docs/DevPlan.md)
IMAG_STD = 1e-2
D_MODEL, NUM_HEADS, D_FF, NUM_LAYERS = 128, 2, 512, 2
NORM_EPS = 1e-12

N_BOOTSTRAP_SENTENCES = 150
N_BOOTSTRAP_EPOCHS = 20
BOOTSTRAP_LR = 1e-4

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


def forward_backbone(embeddings, model, input_ids):
    x_real, x_imag = embeddings(input_ids)
    out_real, out_imag = model(x_real, x_imag)
    return out_real, out_imag


def teacher_layer_attn(teacher, hidden_states_per_layer):
    """`attn_probs` par couche, calculés depuis les vrais états cachés
    intermédiaires du maître (cf. limite API `transformers` 5.x déjà
    documentée dans `train_single_layer_distillation.py`)."""
    attns = []
    for i, layer in enumerate(teacher.encoder.layer):
        _, attn_probs = layer.attention.self(hidden_states_per_layer[i])
        attns.append(attn_probs)
    return attns


def student_layer_attn_and_output(embeddings, model, input_ids):
    x_real, x_imag = embeddings(input_ids)
    beta = 1.0 / (D_MODEL // NUM_HEADS) ** 0.5
    attn_probs_per_layer = []
    for layer in model.layers:
        q_r, q_i = layer.attention._split_heads(*layer.attention.q_proj(x_real, x_imag))
        k_r, k_i = layer.attention._split_heads(*layer.attention.k_proj(x_real, x_imag))
        v_r, v_i = layer.attention._split_heads(*layer.attention.v_proj(x_real, x_imag))
        _, _, s_real = hopfield_step(q_r, q_i, k_r, k_i, v_r, v_i, beta)
        attn_probs_per_layer.append(F.log_softmax(beta * s_real, dim=-1))

        attn_real, attn_imag, _ = layer.attention(x_real, x_imag)
        x1_real, x1_imag = layer.attention_norm(x_real + attn_real, x_imag + attn_imag)
        ffn_real, ffn_imag = layer.ffn(x1_real, x1_imag)
        x_real, x_imag = layer.output_norm(x1_real + ffn_real, x1_imag + ffn_imag)
    return x_real, x_imag, attn_probs_per_layer


def bootstrap_distillation(embeddings, model, teacher, tokenizer, sentences):
    print(f"--- Phase 1 : bootstrap/distillation ({len(sentences)} phrases, "
          f"{N_BOOTSTRAP_EPOCHS} epochs) ---")
    params = list(embeddings.parameters()) + list(model.parameters())
    optimizer = torch.optim.AdamW(params, lr=BOOTSTRAP_LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=N_BOOTSTRAP_EPOCHS, eta_min=BOOTSTRAP_LR / 100
    )
    encoded = [tokenizer(s, return_tensors="pt", truncation=True, max_length=64) for s in sentences]

    for epoch in range(N_BOOTSTRAP_EPOCHS):
        total_etat, total_attn, n = 0.0, 0.0, 0
        for enc in encoded:
            input_ids = enc["input_ids"]
            with torch.no_grad():
                teacher_out = teacher(input_ids, output_hidden_states=True)
                hidden_states = teacher_out.hidden_states  # (embed, after L0, after L1)
                teacher_final = hidden_states[-1]
                teacher_attns = teacher_layer_attn(teacher, hidden_states[:-1])

            optimizer.zero_grad()
            out_real, _, student_attns = student_layer_attn_and_output(embeddings, model, input_ids)

            l_etat = F.mse_loss(out_real, teacher_final)
            l_attn = sum(
                F.kl_div(s, t, reduction="batchmean") for s, t in zip(student_attns, teacher_attns)
            ) / len(student_attns)
            loss = l_etat + 0.5 * l_attn
            loss.backward()
            optimizer.step()

            total_etat += l_etat.item()
            total_attn += l_attn.item()
            n += 1
        scheduler.step()
        if epoch % 5 == 0 or epoch == N_BOOTSTRAP_EPOCHS - 1:
            print(f"  epoch {epoch:3d}  L_état={total_etat/n:.6f}  L_attn={total_attn/n:.6f}")
    print()


def evaluate(embeddings, model, head, examples):
    correct, total = 0, 0
    with torch.no_grad():
        for input_ids, label in examples:
            out_real, _ = forward_backbone(embeddings, model, input_ids)
            logits = head(out_real[:, 0, :])
            pred = logits.argmax(dim=-1).item()
            correct += int(pred == label)
            total += 1
    return correct / total


def train_head_only(embeddings, model, head, examples, epochs, lr):
    for p in list(embeddings.parameters()) + list(model.parameters()):
        p.requires_grad_(False)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr)
    for epoch in range(epochs):
        total_loss, n = 0.0, 0
        for input_ids, label in examples:
            with torch.no_grad():
                out_real, _ = forward_backbone(embeddings, model, input_ids)
            optimizer.zero_grad()
            logits = head(out_real[:, 0, :])
            loss = F.cross_entropy(logits, torch.tensor([label]))
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n += 1
        print(f"  [sonde]     epoch {epoch}  loss={total_loss/n:.4f}")


def train_full_finetune(embeddings, model, head, examples, epochs, lr):
    for p in list(embeddings.parameters()) + list(model.parameters()):
        p.requires_grad_(True)
    optimizer = torch.optim.AdamW(
        list(embeddings.parameters()) + list(model.parameters()) + list(head.parameters()), lr=lr
    )
    for epoch in range(epochs):
        total_loss, n = 0.0, 0
        for input_ids, label in examples:
            optimizer.zero_grad()
            out_real, _ = forward_backbone(embeddings, model, input_ids)
            logits = head(out_real[:, 0, :])
            loss = F.cross_entropy(logits, torch.tensor([label]))
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n += 1
        print(f"  [fine-tune] epoch {epoch}  loss={total_loss/n:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-bootstrap", action="store_true")
    parser.add_argument("--structured-embeddings", action="store_true",
                         help="active structured_position_init/structured_word_init (défaut: bruit imag_std)")
    parser.add_argument("--save-checkpoint", type=str, default=None,
                         help="chemin où sauvegarder le squelette+tête entraînés (torch.save)")
    args = parser.parse_args()

    torch.manual_seed(SEED)

    tokenizer = BertTokenizer.from_pretrained("prajjwal1/bert-tiny")
    teacher = BertModel.from_pretrained("prajjwal1/bert-tiny", attn_implementation="eager")
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    config = teacher.config

    embeddings = HermitianEmbeddings(
        vocab_size=config.vocab_size,
        d_model=D_MODEL,
        max_position_embeddings=config.max_position_embeddings,
        type_vocab_size=config.type_vocab_size,
        norm_cls=HermitianLayerNorm,
        norm_eps=NORM_EPS,
    )
    model = HermitianBertModel(
        D_MODEL, NUM_HEADS, NUM_LAYERS, D_FF, norm_cls=HermitianLayerNorm, norm_eps=NORM_EPS
    )
    all_tokens = tokenizer.convert_ids_to_tokens(list(range(config.vocab_size)))
    word_reserved_mask = torch.tensor(["unused" in t for t in all_tokens])
    project_bert_embeddings(
        embeddings, teacher.embeddings, imag_std=IMAG_STD,
        structured_position_init=args.structured_embeddings,
        structured_word_init=args.structured_embeddings,
        word_reserved_mask=word_reserved_mask,
    )
    project_bert_model(model, teacher, imag_std=IMAG_STD)

    print("Chargement de SST-2...")
    sst2 = load_dataset("stanfordnlp/sst2")

    bootstrap_sentences = [sst2["train"][i]["sentence"] for i in range(N_BOOTSTRAP_SENTENCES)]
    if not args.skip_bootstrap:
        bootstrap_distillation(embeddings, model, teacher, tokenizer, bootstrap_sentences)
    else:
        print("--- Phase 1 : bootstrap sauté (--skip-bootstrap) ---\n")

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

    torch.manual_seed(HEAD_SEED)  # découple l'init de la tête de tout ce qui précède (cf. docs/DevPlan.md)
    head = ClassificationHead(D_MODEL)

    print("--- Phase 2 : sonde gelée (avant apprentissage fin) ---")
    train_head_only(embeddings, model, head, train_examples, N_PROBE_EPOCHS, PROBE_LR)
    acc_before = evaluate(embeddings, model, head, val_examples)
    print(f"Accuracy validation (sonde, squelette gelé) : {acc_before:.4f}\n")

    print("--- Phase 3 : fine-tuning complet (après apprentissage fin) ---")
    train_full_finetune(embeddings, model, head, train_examples, N_FINETUNE_EPOCHS, FINETUNE_LR)
    acc_after = evaluate(embeddings, model, head, val_examples)
    print(f"Accuracy validation (fine-tuning complet) : {acc_after:.4f}\n")

    print(f"Résumé : sonde gelée={acc_before:.4f}  ->  fine-tuning complet={acc_after:.4f}")

    if args.save_checkpoint:
        torch.save(
            {"embeddings": embeddings.state_dict(), "model": model.state_dict(), "head": head.state_dict()},
            args.save_checkpoint,
        )
        print(f"Squelette entraîné sauvegardé : {args.save_checkpoint}")


if __name__ == "__main__":
    main()
