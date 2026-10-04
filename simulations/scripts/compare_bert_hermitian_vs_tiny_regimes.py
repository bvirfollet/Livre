"""Script confirmatoire — Comparatif BERT Hermitien vs BERT Classique (bert-tiny)
sous 3 Régimes Dynamiques et Dissipatifs (protocole du 2026-09-26).

Document de spécification : `docs/protocole_comparatif_bert_hermitien_vs_tiny_2026-09-26.md`

Régimes d'évaluation :
  - Régime 1 : K_ana = 0.0,  τ = τ_nat (effondrement naturel unitaire)
  - Régime 2a: K_ana = 1.0,  τ = τ_nat (décohérence modérée à τ_nat)
  - Régime 2b: K_ana = 1.0,  τ = 0.5 * τ_nat (déphasage précoce)
  - Régime 2c: K_ana = 1.0,  τ = 0.51 (deux cycles de respiration RMS = 2 * 0.255)
  - Régime 3 : K_ana = 5.0,  τ = 2.0 * τ_nat (régime Zénon sur-critique)

Échantillon pré-enregistré :
  - BACKBONE_SEEDS = [1337, 2024]
  - HEAD_SEEDS = [777, 778, 779]
  - Tête bicanale pour l'hermitien (71.79% accuracy démontrée le 26/09)
  - Tête classique pour bert-tiny

Génère et sauvegarde les résultats bruts dans `docs/results/comparison_hermitian_vs_tiny_regimes_2026-09-26.json`.
"""

import copy
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn.functional as F
from datasets import load_dataset
from scipy import stats
from transformers import BertModel, BertTokenizer

import train_full_model_sst2 as herm
import train_full_model_sst2_baseline as base
from run_order_effect_kana_sweep import relax_and_measure_batched
from run_order_effect_validation import (
    build_layer_operators,
    dominant_eigenvector_projector,
    shared_ffn_attractor_projector,
)
from src.hermitian.embeddings import HermitianEmbeddings
from src.hermitian.layer import HermitianBertModel
from src.hermitian.norm import HermitianLayerNorm
from src.weights.projector import project_bert_embeddings, project_bert_model

BACKBONE_SEEDS = [1337, 2024]
HEAD_SEEDS = [777, 778, 779]
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "results")
T_RESPIRATION = 0.255  # Période du signal a_rel(t)


def compute_operator_non_normality(w_total):
    """Calcule l'indicateur de non-normalité ||W W† - W† W||_F."""
    w_dag = w_total.conj().T
    comm = w_total @ w_dag - w_dag @ w_total
    return comm.norm(p="fro").item()


def compute_tau_nat(w_total):
    """Calcule le temps d'effondrement naturel τ_nat = π / Δλ_dom."""
    eigvals = torch.linalg.eigh(w_total)[0].abs()
    sorted_vals, _ = torch.sort(eigvals, descending=True)
    if len(sorted_vals) >= 2:
        gap = (sorted_vals[0] - sorted_vals[1]).item()
        gap = max(gap, 1e-4)
    else:
        gap = 1.0
    return math.pi / gap


def evaluate_order_effect_under_regime(layer0, x_real, x_imag, k_ana, tau_relax, m_trajectories=200, seed=2718):
    """Mesure ΔP sur une phrase sous une durée τ_relax et un K_ana donnés."""
    num_tokens = x_real.shape[1]
    w_att, w_ffn = build_layer_operators(layer0, x_real, x_imag)
    w_total = w_att + w_ffn

    _, eigvecs_att = torch.linalg.eigh(w_att)
    eigvals_total, eigvecs_total = torch.linalg.eigh(w_total)
    proj_a = dominant_eigenvector_projector(eigvecs_att)
    proj_b = shared_ffn_attractor_projector(w_ffn, num_tokens, herm.D_MODEL)

    z0 = torch.complex(x_real[0], x_imag[0]).reshape(-1).to(torch.complex64)
    z0 = z0 / z0.norm()

    n_substeps = 40
    dt_small = tau_relax / n_substeps
    u_small = torch.linalg.matrix_exp(-1j * w_total * dt_small)
    generator = torch.Generator().manual_seed(seed)

    state_a = proj_a @ z0
    state_b = proj_b @ z0

    p_ab = relax_and_measure_batched(state_a, eigvecs_total, proj_b, k_ana, dt_small, n_substeps, u_small, m_trajectories, generator)
    p_ba = relax_and_measure_batched(state_b, eigvecs_total, proj_a, k_ana, dt_small, n_substeps, u_small, m_trajectories, generator)

    delta_p = abs(p_ab - p_ba)
    non_normality = compute_operator_non_normality(w_total)
    tau_nat = compute_tau_nat(w_total)

    return {
        "p_ab": p_ab,
        "p_ba": p_ba,
        "delta_p": delta_p,
        "non_normality": non_normality,
        "tau_nat": tau_nat,
    }


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_file = os.path.join(RESULTS_DIR, "comparison_hermitian_vs_tiny_regimes_2026-09-26.json")

    print("=========================================================================")
    print("PROTOCOLE CONFIRMATOIRE — BERT HERMITIEN (BICANAL) vs BERT-TINY CLASSIQUE")
    print("=========================================================================\n")

    tokenizer = BertTokenizer.from_pretrained("prajjwal1/bert-tiny")
    teacher = BertModel.from_pretrained("prajjwal1/bert-tiny", attn_implementation="eager")
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    config = teacher.config

    sst2 = load_dataset("stanfordnlp/sst2")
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

    results = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "hermitian_bichannel": [],
        "classical_baseline": [],
        "regime_diagnostics": {},
    }

    # -------------------------------------------------------------------------
    # 1. Évaluation des Squelettes Hermitiens (Bicanaux)
    # -------------------------------------------------------------------------
    print(">>> 1. Entraînement et évaluation des Squelettes Hermitiens (Bicanal z_real ⊕ z_imag) ...")
    for b_seed in BACKBONE_SEEDS:
        print(f"\n--- Backbone Hermitien (seed={b_seed}) ---")
        torch.manual_seed(b_seed)

        embeddings = HermitianEmbeddings(
            vocab_size=config.vocab_size, d_model=herm.D_MODEL,
            max_position_embeddings=config.max_position_embeddings,
            type_vocab_size=config.type_vocab_size, norm_cls=HermitianLayerNorm, norm_eps=herm.NORM_EPS,
        )
        model = HermitianBertModel(
            herm.D_MODEL, herm.NUM_HEADS, herm.NUM_LAYERS, herm.D_FF, norm_cls=HermitianLayerNorm, norm_eps=herm.NORM_EPS,
        )
        all_tokens = tokenizer.convert_ids_to_tokens(list(range(config.vocab_size)))
        word_reserved_mask = torch.tensor(["unused" in t for t in all_tokens])
        project_bert_embeddings(
            embeddings, teacher.embeddings, imag_std=herm.IMAG_STD,
            structured_position_init=True, structured_word_init=True, word_reserved_mask=word_reserved_mask,
        )
        project_bert_model(model, teacher, imag_std=herm.IMAG_STD)
        herm.bootstrap_distillation(embeddings, model, teacher, tokenizer, bootstrap_sentences, gamma_hopfield=0.0)

        # Calcul des régimes dynamiques sur une phrase exemple de validation
        sample_sentence = sst2["validation"][0]["sentence"]
        enc_sample = tokenizer(sample_sentence, return_tensors="pt")["input_ids"]
        with torch.no_grad():
            x_r_sample, x_i_sample = embeddings(enc_sample)
        layer0 = model.layers[0]

        # Détermination de tau_nat
        w_att_sample, w_ffn_sample = build_layer_operators(layer0, x_r_sample, x_i_sample)
        w_tot_sample = w_att_sample + w_ffn_sample
        tau_nat = compute_tau_nat(w_tot_sample)
        tau_court = 0.5 * tau_nat
        tau_long = 2.0 * tau_nat
        tau_resp = 2.0 * T_RESPIRATION

        print(f"  [Diagnostics Dynamiques] τ_nat = {tau_nat:.3f}s | τ_court = {tau_court:.3f}s | τ_resp = {tau_resp:.3f}s | τ_long = {tau_long:.3f}s")

        # Sweep des 5 régimes sur sample_sentence
        regimes_map = {
            "Régime 1 (K=0, τ_nat)": (0.0, tau_nat),
            "Régime 2a (K=1, τ_nat)": (1.0, tau_nat),
            "Régime 2b (K=1, τ_court)": (1.0, tau_court),
            "Régime 2c (K=1, 2×T_resp)": (1.0, tau_resp),
            "Régime 3 (K=5, τ_long)": (5.0, tau_long),
        }

        backbone_regimes_res = {}
        for reg_name, (k_val, tau_val) in regimes_map.items():
            diag = evaluate_order_effect_under_regime(layer0, x_r_sample, x_i_sample, k_val, tau_val)
            backbone_regimes_res[reg_name] = diag
            print(f"    {reg_name:<25} -> ΔP={diag['delta_p']:.4e} | non_norm={diag['non_normality']:.2f}")

        # Entraînement des têtes indépendantes
        backbone_state = {"embeddings": copy.deepcopy(embeddings.state_dict()), "model": copy.deepcopy(model.state_dict())}
        for h_seed in HEAD_SEEDS:
            embeddings.load_state_dict(backbone_state["embeddings"])
            model.load_state_dict(backbone_state["model"])
            torch.manual_seed(h_seed)

            head = herm.ClassificationHead(herm.D_MODEL, bichannel=True)
            herm.train_head_only(embeddings, model, head, train_examples, herm.N_PROBE_EPOCHS, herm.PROBE_LR)
            acc_probe = herm.evaluate(embeddings, model, head, val_examples)

            herm.train_full_finetune(embeddings, model, head, train_examples, herm.N_FINETUNE_EPOCHS, herm.FINETUNE_LR)
            acc_finetune = herm.evaluate(embeddings, model, head, val_examples)

            print(f"  Head seed {h_seed} : sonde={acc_probe:.4f} -> fine-tuning={acc_finetune:.4f}")
            results["hermitian_bichannel"].append({
                "backbone_seed": b_seed,
                "head_seed": h_seed,
                "acc_probe": acc_probe,
                "acc_finetune": acc_finetune,
                "regimes_diagnostics": backbone_regimes_res,
            })

    # -------------------------------------------------------------------------
    # 2. Évaluation de la Référence Classique (bert-tiny unicanal)
    # -------------------------------------------------------------------------
    print("\n>>> 2. Entraînement et évaluation du Baseline Classique (bert-tiny unicanal) ...")
    torch.manual_seed(base.SEED)
    class_backbone = BertModel.from_pretrained("prajjwal1/bert-tiny", attn_implementation="eager")
    class_backbone_state = copy.deepcopy(class_backbone.state_dict())

    for h_seed in HEAD_SEEDS:
        class_backbone.load_state_dict(class_backbone_state)
        torch.manual_seed(h_seed)

        head = base.ClassificationHead(base.D_MODEL)
        base.train_head_only(class_backbone, head, train_examples, base.N_PROBE_EPOCHS, base.PROBE_LR)
        acc_probe = base.evaluate(class_backbone, head, val_examples)

        base.train_full_finetune(class_backbone, head, train_examples, base.N_FINETUNE_EPOCHS, base.FINETUNE_LR)
        acc_finetune = base.evaluate(class_backbone, head, val_examples)

        print(f"  Classique Head seed {h_seed} : sonde={acc_probe:.4f} -> fine-tuning={acc_finetune:.4f}")
        results["classical_baseline"].append({
            "head_seed": h_seed,
            "acc_probe": acc_probe,
            "acc_finetune": acc_finetune,
        })

    # -------------------------------------------------------------------------
    # 3. Test de Significativité Statistique (Welch t-test)
    # -------------------------------------------------------------------------
    herm_accs = [r["acc_finetune"] for r in results["hermitian_bichannel"]]
    class_accs = [r["acc_finetune"] for r in results["classical_baseline"]]

    mean_herm = sum(herm_accs) / len(herm_accs)
    mean_class = sum(class_accs) / len(class_accs)

    t_stat, p_val = stats.ttest_ind(herm_accs, class_accs, equal_var=False)

    results["statistical_summary"] = {
        "hermitian_mean_acc": mean_herm,
        "classical_mean_acc": mean_class,
        "welch_t_stat": float(t_stat),
        "welch_p_value": float(p_val),
        "hypothesis_rejected": bool(p_val < 0.05),
    }

    print("\n=========================================================================")
    print("BILAN ET RÉSULTAT STATISTIQUE PRE-ENREGISTRÉ")
    print("=========================================================================")
    print(f"Moyenne Accuracy Hermitienne Bicanale : {mean_herm:.4f} (N={len(herm_accs)})")
    print(f"Moyenne Accuracy Classique bert-tiny  : {mean_class:.4f} (N={len(class_accs)})")
    print(f"Test de Welch : t = {t_stat:.4f}, p = {p_val:.6f}")
    if p_val < 0.05:
        print("RESULTAT : Rejet de H0 ! Écart significatif (p < 0.05) en faveur du BERT Hermitien Bicanal.")
    else:
        print("RESULTAT : Non-rejet de H0 au seuil p < 0.05.")

    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nRésultats complets sauvegardés dans : {out_file}")


if __name__ == "__main__":
    main()
