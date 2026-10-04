"""Spike — découplage événementiel encodeur/décodeur, sur données réelles
(2026-09-27).

Suite de `spike_synaptic_event_handoff.py` (validé sur un paysage-jouet
à 8 bassins) et de `HermitianCrossAttention` (testée unitairement) :
premier assemblage bout-en-bout sur de vraies phrases.

Pipeline :
  1. BERT-H encode la phrase (couche 0), construit son propre générateur
     `W_total=W_att+W_ffn` (même construction que
     `run_order_effect_validation.py`/`run_order_effect_kana_sweep.py`).
  2. L'état (embedding aplati) évolue sous `Y` (vol unitaire libre) avec
     un taux de collapse endogène `λ_saut(t)=K0·R(t)^γ` (`R` = paramètre
     d'ordre de Kuramoto **inter-tokens** — `r_cross_token`, pas le `R`
     aplati du premier essai, dont l'échelle ~0,01-0,1 sur de vraies
     phrases ne déclenchait jamais de saut, cf. `explore_incoherence_detector.py`).
     Réglage final `K0=1,0/γ=4,0` (recalibré le 2026-09-27 : `γ=2,0`
     collapsait quasi instantanément sur le bruit de fond de `R_cross` à
     `t=0` (~0,5, déjà proche du seuil) ; `γ=6,0` ne collapsait plus
     jamais dans la fenêtre ; `γ=4,0` laisse une vraie fenêtre de
     délibération se déployer tout en restant atteignable).
  3. **Collapse** : projection de Born sur la base propre de `W_total`
     (décision de Bertrand, 2026-09-20 — cf. `docs/DevPlan.md`, section
     Y/K_ana faible) → état gelé, transmis à la suite.
     **Timeout** : aucun collapse forcé (correction de Bertrand,
     2026-09-27) — état explicite « non-résolu / en délibération »
     retourné tel quel, rien n'est transmis au décodeur.
  4. Si collapse : `HermitianCrossAttention` lit la mémoire gelée
     (requête = l'état gelé à la position du token masqué), puis la tête
     MLM déjà entraînée (`trained_mlm_bichannel_2026-09-27.pt`) verbalise
     la sortie de la cross-attention — le décodeur ne « mesure » BERT-H
     qu'une fois, après effondrement, jamais pendant le vol unitaire.

Statut : spike de faisabilité (2h), pas un protocole confirmatoire —
quelques phrases, pas de seuil pré-enregistré. Objectif : vérifier que
le branchement complet (physique de collapse + cross-attention +
verbalisation) fonctionne sans erreur et produit un signal non trivial,
avant d'investir dans un vrai décodeur autorégressif (Phase 3).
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
from train_mlm_wikitext import MLMHead
from src.hermitian.cross_attention import HermitianCrossAttention
from src.hermitian.embeddings import HermitianEmbeddings
from src.hermitian.layer import HermitianBertModel
from src.hermitian.norm import HermitianLayerNorm

HERMITIAN_MLM_CHECKPOINT = "docs/results/trained_mlm_bichannel_2026-09-27.pt"
K0, GAMMA = 1.0, 4.0  # recalibré (2026-09-27)
DT_TOTAL, N_SUBSTEPS = 20.0, 200
SEED = 7070

SENTENCES = [
    "the war ended in [MASK] after years of fighting.",
    "the author of the [MASK] was born in france.",
]


def order_parameter(z):
    return z.sum().abs().item() / z.abs().sum().item()


def r_cross_token(z, num_tokens, d_model):
    """R par dimension, à travers les tokens (les tokens comme
    oscillateurs de Kuramoto) — échelle ~0,4-0,7 sur des phrases réelles,
    contrairement à `order_parameter` sur le vecteur aplati (~0,01-0,1,
    trop dilué pour déclencher un collapse dans une fenêtre raisonnable,
    cf. `explore_incoherence_detector.py`)."""
    z_tokens = z.reshape(num_tokens, d_model)
    return torch.tensor([order_parameter(z_tokens[:, k]) for k in range(d_model)]).mean().item()


def evolve_with_collapse(z0, w_total, num_tokens, d_model, generator):
    """Vol unitaire + collapse endogène de Born sur la base propre de
    `w_total`. Retourne (état_final, statut) — statut ∈ {"collapse","timeout"}.
    Aucune lecture forcée en cas de timeout (cf. docstring du module)."""
    eigvals, eigvecs = torch.linalg.eigh(w_total)
    dt_small = DT_TOTAL / N_SUBSTEPS
    u_small = torch.linalg.matrix_exp(-1j * w_total * dt_small)
    z = z0.clone()

    for step in range(N_SUBSTEPS):
        z = u_small @ z
        r = r_cross_token(z, num_tokens, d_model)
        rate = K0 * (r**GAMMA)
        p_jump = 1.0 - math.exp(-rate * dt_small) if rate > 0 else 0.0
        if p_jump > 0 and torch.rand((), generator=generator).item() < p_jump:
            proj_env = eigvecs.conj().T @ z
            probs = (proj_env.abs() ** 2)
            probs = probs / probs.sum()
            outcome = torch.multinomial(probs, 1, generator=generator).item()
            z_collapsed = eigvecs[:, outcome]
            return z_collapsed, "collapse", step, r
    return z, "timeout", None, None


def main() -> None:
    checkpoint = torch.load(HERMITIAN_MLM_CHECKPOINT, map_location="cpu")
    tokenizer = BertTokenizer.from_pretrained("prajjwal1/bert-tiny")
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
    layer0 = model.layers[0]

    torch.manual_seed(0)
    cross_attn = HermitianCrossAttention(D_MODEL, NUM_HEADS)
    cross_attn.eval()

    generator = torch.Generator().manual_seed(SEED)

    for sentence in SENTENCES:
        print(f"\n=== \"{sentence}\" ===")
        enc = tokenizer(sentence, return_tensors="pt")
        input_ids = enc["input_ids"]
        mask_positions = (input_ids[0] == tokenizer.mask_token_id).nonzero(as_tuple=True)[0]
        if len(mask_positions) == 0:
            print("  (aucun [MASK], phrase ignorée)")
            continue
        mask_pos = mask_positions[0].item()
        T = input_ids.shape[1]

        with torch.no_grad():
            x_real, x_imag = embeddings(input_ids)
        w_att, w_ffn = build_layer_operators(layer0, x_real, x_imag)
        w_total = w_att + w_ffn

        z0 = torch.complex(x_real[0], x_imag[0]).reshape(-1).to(torch.complex64)
        z0 = z0 / z0.norm()

        z_final, status, step, r_at_collapse = evolve_with_collapse(z0, w_total, T, D_MODEL, generator)

        if status == "timeout":
            print(f"  Statut : NON-RÉSOLU / en délibération (aucun collapse en {N_SUBSTEPS} sous-pas)")
            print("  -> aucune lecture transmise au décodeur (pas de fallback forcé).")
            continue

        print(f"  Statut : COLLAPSE au pas {step}/{N_SUBSTEPS}  (R au moment du saut = {r_at_collapse:.4f})")

        mem = z_final.reshape(T, D_MODEL)
        mem_real, mem_imag = mem.real.unsqueeze(0), mem.imag.unsqueeze(0)
        query_real = mem_real[:, mask_pos:mask_pos + 1, :]
        query_imag = mem_imag[:, mask_pos:mask_pos + 1, :]

        with torch.no_grad():
            out_real, out_imag = cross_attn(query_real, query_imag, mem_real, mem_imag)
            logits = head(out_real[:, 0, :], out_imag[:, 0, :])
            probs = torch.softmax(logits[0], dim=-1)
        top_probs, top_ids = probs.topk(5)
        tokens = tokenizer.convert_ids_to_tokens(top_ids.tolist())
        print("  Verbalisation (post-collapse, via cross-attention) : "
              + ", ".join(f"{t} ({p:.3f})" for t, p in zip(tokens, top_probs.tolist())))


if __name__ == "__main__":
    main()
