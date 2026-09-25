"""Protocole confirmatoire multi-seed — hermitien vs `bert-tiny`
classique sur SST-2, **pré-enregistré le 2026-09-25** (cf.
`docs/DevPlan.md`) avant tout calcul de significativité, conformément à
la discipline de falsifiabilité du projet.

**Question** : à budget d'entraînement identique, l'accuracy finale
(après fine-tuning) du pipeline hermitien distillé diffère-t-elle de
celle du `bert-tiny` classique, au-delà de ce qu'explique la variabilité
d'initialisation (tête de classification, bruit imaginaire du squelette
hermitien) ?

**Stratégie « multi-tête »** (amortit le coût du bootstrap, qui reste
la portion la plus chère du pipeline hermitien) : pour chaque graine de
squelette hermitien (`BACKBONE_SEEDS`, un bootstrap par graine —
coûteux), plusieurs têtes de classification indépendantes
(`HEAD_SEEDS`, bon marché) sont sondées puis finement ajustées
séparément — le squelette est **réinitialisé à son état post-bootstrap
exact** avant chaque tête (jamais laissé dans l'état post-fine-tuning
d'une tête précédente). Le classique n'a pas de variabilité de
squelette (`bert-tiny` est déterministe, aucun bruit) — seule la
variabilité de tête s'applique, avec le même jeu `HEAD_SEEDS`.

**Échantillon pré-enregistré** :
- `BACKBONE_SEEDS = [1337, 2024]` (hermitien seulement — 2 bootstraps).
- `HEAD_SEEDS = [777, 778, 779]` (les deux architectures — 3 têtes par
  squelette).
- Total : 2×3=6 runs hermitiens, 1×3=3 runs classiques (un seul
  squelette classique, déterministe) — **9 runs**, budget CPU estimé
  ~45-55 minutes (mesuré sur le premier run de chaque type).
- Embeddings hermitiennes : `structured_position_init=True`,
  `structured_word_init=True` (plongement laplacien réel, cf. commits du
  2026-09-25) — configuration retenue pour ce protocole, pas la version
  bruit (déjà montrée équivalente en tendance sur un seul run).

**Critère de décision, fixé avant tout calcul** : test de Welch (deux
échantillons de variance potentiellement inégale, `scipy.stats.ttest_ind`
avec `equal_var=False`) sur l'accuracy finale (fine-tuning complet)
hermitien vs classique, seuil `p<0,05` (bilatéral — pas de direction
présupposée). **Rappel de portée** : un rejet de l'hypothèse nulle avec
seulement 6 vs 3 échantillons est une indication, pas une preuve
statistique forte — ce protocole vise une première estimation de la
variance inter-run, pas une conclusion définitive au niveau `Simulations_API.md`.

**Résultat, décision de citation** : rempli après exécution, cf. section
correspondante de `docs/DevPlan.md` — jamais godé a posteriori.
"""

import argparse
import copy
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from scipy import stats

import train_full_model_sst2 as herm
import train_full_model_sst2_baseline as base
from src.hermitian.embeddings import HermitianEmbeddings
from src.hermitian.layer import HermitianBertModel
from src.hermitian.norm import HermitianLayerNorm
from src.weights.projector import project_bert_embeddings, project_bert_model

BACKBONE_SEEDS = [1337, 2024]
HEAD_SEEDS = [777, 778, 779]
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "results")


def build_hermitian_backbone(seed: int, tokenizer, teacher, config, sst2, bootstrap_sentences, gamma_hopfield=0.0):
    torch.manual_seed(seed)
    embeddings = HermitianEmbeddings(
        vocab_size=config.vocab_size, d_model=herm.D_MODEL,
        max_position_embeddings=config.max_position_embeddings,
        type_vocab_size=config.type_vocab_size,
        norm_cls=HermitianLayerNorm, norm_eps=herm.NORM_EPS,
    )
    model = HermitianBertModel(
        herm.D_MODEL, herm.NUM_HEADS, herm.NUM_LAYERS, herm.D_FF,
        norm_cls=HermitianLayerNorm, norm_eps=herm.NORM_EPS,
    )
    all_tokens = tokenizer.convert_ids_to_tokens(list(range(config.vocab_size)))
    word_reserved_mask = torch.tensor(["unused" in t for t in all_tokens])
    project_bert_embeddings(
        embeddings, teacher.embeddings, imag_std=herm.IMAG_STD,
        structured_position_init=True, structured_word_init=True,
        word_reserved_mask=word_reserved_mask,
    )
    project_bert_model(model, teacher, imag_std=herm.IMAG_STD)
    herm.bootstrap_distillation(embeddings, model, teacher, tokenizer, bootstrap_sentences, gamma_hopfield)
    return embeddings, model


def run_hermitian_head(embeddings, model, backbone_state, head_seed, train_examples, val_examples, gamma_hopfield=0.0):
    embeddings.load_state_dict(backbone_state["embeddings"])
    model.load_state_dict(backbone_state["model"])
    torch.manual_seed(head_seed)
    head = herm.ClassificationHead(herm.D_MODEL)

    herm.train_head_only(embeddings, model, head, train_examples, herm.N_PROBE_EPOCHS, herm.PROBE_LR)
    acc_before = herm.evaluate(embeddings, model, head, val_examples)
    herm.train_full_finetune(
        embeddings, model, head, train_examples, herm.N_FINETUNE_EPOCHS, herm.FINETUNE_LR, gamma_hopfield
    )
    acc_after = herm.evaluate(embeddings, model, head, val_examples)
    return acc_before, acc_after


def run_classical_head(backbone, backbone_state, head_seed, train_examples, val_examples):
    backbone.load_state_dict(backbone_state)
    torch.manual_seed(head_seed)
    head = base.ClassificationHead(base.D_MODEL)

    base.train_head_only(backbone, head, train_examples, base.N_PROBE_EPOCHS, base.PROBE_LR)
    acc_before = base.evaluate(backbone, head, val_examples)
    base.train_full_finetune(backbone, head, train_examples, base.N_FINETUNE_EPOCHS, base.FINETUNE_LR)
    acc_after = base.evaluate(backbone, head, val_examples)
    return acc_before, acc_after


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hopfield-coupling", action="store_true",
                         help="active le couplage explicite ||V-K||^2+||W2-W1^T||^2 côté hermitien")
    args = parser.parse_args()
    gamma_hopfield = herm.GAMMA_HOPFIELD if args.hopfield_coupling else 0.0
    tag = "hopfield_coupling" if args.hopfield_coupling else "baseline"
    results_path = os.path.join(RESULTS_DIR, f"multiseed_sst2_2026-09-25_{tag}.json")

    t_start = time.time()
    tokenizer = herm.BertTokenizer.from_pretrained("prajjwal1/bert-tiny")
    teacher = herm.BertModel.from_pretrained("prajjwal1/bert-tiny", attn_implementation="eager")
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    config = teacher.config

    print("Chargement de SST-2...")
    sst2 = herm.load_dataset("stanfordnlp/sst2")
    bootstrap_sentences = [sst2["train"][i]["sentence"] for i in range(herm.N_BOOTSTRAP_SENTENCES)]
    train_examples = [
        (tokenizer(sst2["train"][i]["sentence"], return_tensors="pt", truncation=True, max_length=64)["input_ids"],
         sst2["train"][i]["label"])
        for i in range(herm.N_TRAIN_EXAMPLES)
    ]
    val_examples = [
        (tokenizer(ex["sentence"], return_tensors="pt", truncation=True, max_length=64)["input_ids"], ex["label"])
        for ex in sst2["validation"]
    ]

    results = {"hermitian": [], "classical": []}

    for backbone_seed in BACKBONE_SEEDS:
        print(f"\n=== Squelette hermitien, seed={backbone_seed} : bootstrap ===")
        embeddings, model = build_hermitian_backbone(
            backbone_seed, tokenizer, teacher, config, sst2, bootstrap_sentences, gamma_hopfield
        )
        backbone_state = {
            "embeddings": copy.deepcopy(embeddings.state_dict()),
            "model": copy.deepcopy(model.state_dict()),
        }
        for head_seed in HEAD_SEEDS:
            print(f"  -- tête head_seed={head_seed} --")
            acc_before, acc_after = run_hermitian_head(
                embeddings, model, backbone_state, head_seed, train_examples, val_examples, gamma_hopfield
            )
            print(f"     sonde={acc_before:.4f}  fine-tuning={acc_after:.4f}")
            results["hermitian"].append({
                "backbone_seed": backbone_seed, "head_seed": head_seed,
                "acc_probe": acc_before, "acc_finetune": acc_after,
            })

    print("\n=== Squelette classique (déterministe, un seul) ===")
    backbone = base.BertModel.from_pretrained("prajjwal1/bert-tiny", attn_implementation="eager")
    backbone_state = copy.deepcopy(backbone.state_dict())
    for head_seed in HEAD_SEEDS:
        print(f"  -- tête head_seed={head_seed} --")
        acc_before, acc_after = run_classical_head(
            backbone, backbone_state, head_seed, train_examples, val_examples
        )
        print(f"     sonde={acc_before:.4f}  fine-tuning={acc_after:.4f}")
        results["classical"].append({
            "head_seed": head_seed, "acc_probe": acc_before, "acc_finetune": acc_after,
        })

    herm_finetune = [r["acc_finetune"] for r in results["hermitian"]]
    class_finetune = [r["acc_finetune"] for r in results["classical"]]
    t_stat, p_value = stats.ttest_ind(herm_finetune, class_finetune, equal_var=False)

    print("\n=== Résumé ===")
    print(f"Hermitien  (n={len(herm_finetune)}) : moyenne={sum(herm_finetune)/len(herm_finetune):.4f}  "
          f"valeurs={[round(v,4) for v in herm_finetune]}")
    print(f"Classique  (n={len(class_finetune)}) : moyenne={sum(class_finetune)/len(class_finetune):.4f}  "
          f"valeurs={[round(v,4) for v in class_finetune]}")
    print(f"Test de Welch : t={t_stat:.3f}  p={p_value:.4f}  "
          f"({'significatif' if p_value < 0.05 else 'non significatif'} à p<0,05, pré-enregistré)")
    print(f"Temps total : {(time.time()-t_start)/60:.1f} min")

    results["welch_t_stat"] = float(t_stat)
    results["welch_p_value"] = float(p_value)
    results["gamma_hopfield"] = gamma_hopfield
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Résultats sauvegardés : {results_path}")


if __name__ == "__main__":
    main()
