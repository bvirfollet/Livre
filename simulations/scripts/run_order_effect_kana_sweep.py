"""Modulation de `K_ana` entre les deux mesures de l'effet d'ordre —
remarque de Bertrand du 2026-09-26 (cf.
`contributions/claude/protocole_correctifs_non_commutativite_2026-09-26.md`,
addendum) : le test `run_order_effect_validation.py` (évolution unitaire
pure entre `Π_A` et `Π_B`) ne force jamais le système à réellement
« payer » l'effondrement de `A` — la cohérence de phase reste
intégralement disponible. Ce n'est pas un test de l'effet d'ordre tel
qu'il apparaîtrait dans un système ayant réellement décohéré.

**Prédiction à tester** (théorie des systèmes quantiques ouverts,
Lindblad/trajectoires quantiques) : `ΔP(K_ana)=|P(A→B)-P(B→A)|` devrait
être nul à `K_ana=0` (interférence pure, réversible — de simples
oscillations de Rabi, pas un effet d'ordre cognitif), passer par un
maximum à `K_ana` modéré, puis retomber vers zéro à `K_ana≫1` (gel de
Zénon classique — la dissipation détruit l'interférence si vite que les
probabilités deviennent de simples fréquences classiques,
`P(A→B)=P(B|A)P(A)=P(B→A)`). Une courbe en cloche serait un test de
falsifiabilité direct de la thèse du manuscrit (non-commutativité
cognitive = propriété de l'interstice quantique/dissipatif, pas du
régime classique).

**Décisions de Bertrand (2026-09-26), fixées avant tout codage** :
- `Δτ_relax` **fixe** (`2,0`, l'ordre d'une période de battement),
  identique pour toutes les valeurs de `K_ana` — ne pas la faire varier
  en `5/K_ana` (confondrait le temps d'évolution et le taux de
  dissipation). C'est ce temps fixe qui laisse `K_ana·Δτ` balayer
  naturellement du sous-critique au sur-critique.
- Base de mesure de l'environnement pendant la relaxation : base propre
  de `W_total` (pas une base liée à `A`/`B` — éviterait un effet Zénon
  artificiel sur les observables mesurées elles-mêmes).
- `M=200` trajectoires par valeur de `K_ana`.

**Construction** : réutilise le harnais de trajectoires quantiques à
sauts de Poisson déjà bâti et validé dans ce projet (même schéma que
`run_n_basin_endogenous_kana.py`/`run_kana_validation_trained.py`) —
aucun nouveau formalisme de dissipateur de Lindblad. `Π_A`/`Π_B` et la
construction de `W_att`/`W_ffn` réutilisent telles quelles les fonctions
de `run_order_effect_validation.py` (rang 1 pour `A`, sous-espace propre
dégénéré complet pour `B`, cf. correctif du 2026-09-26).

Nécessite un checkpoint entraîné (cf. `run_kana_validation_trained.py`).

Statut : exploratoire, pas un protocole confirmatoire.
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from datasets import load_dataset
from transformers import BertTokenizer

from run_order_effect_validation import (
    D_MODEL,
    D_FF,
    MAX_POSITION,
    NORM_EPS,
    NUM_HEADS,
    NUM_LAYERS,
    TYPE_VOCAB_SIZE,
    VOCAB_SIZE,
    build_layer_operators,
    dominant_eigenvector_projector,
    shared_ffn_attractor_projector,
)
from src.hermitian.embeddings import HermitianEmbeddings
from src.hermitian.layer import HermitianBertModel
from src.hermitian.norm import HermitianLayerNorm

N_SENTENCES = 3  # coût Monte-Carlo — passe réduite avant d'étendre à 8
K_ANA_GRID = [0.0, 0.5, 1.0, 2.0, 5.0, 10.0]
DT_TAU_RELAX = 2.0  # fixe (décision de Bertrand, 2026-09-26) — pas 5/K_ana
N_SUBSTEPS_RELAX = 40
M_TRAJECTORIES = 200
SEED = 2718


def relax_and_measure_batched(state0, eigvecs_total, proj_measure, k_ana, dt_small, n_substeps, u_small, m_trajectories, generator):
    """Évolution vectorisée par batch de `M` trajectoires en parallèle."""
    Z = state0.unsqueeze(0).repeat(m_trajectories, 1)
    p_jump = 1.0 - math.exp(-k_ana * dt_small) if k_ana > 0 else 0.0

    with torch.no_grad():
        for _ in range(n_substeps):
            Z = Z @ u_small.T
            if p_jump > 0:
                rands = torch.rand(m_trajectories, generator=generator)
                jump_mask = rands < p_jump
                n_jumps = jump_mask.sum().item()
                if n_jumps > 0:
                    Z_jump = Z[jump_mask]
                    proj_env = Z_jump @ eigvecs_total.conj()
                    probs = proj_env.abs() ** 2
                    probs = probs / probs.sum(dim=-1, keepdim=True)
                    outcomes = torch.multinomial(probs, 1, generator=generator).squeeze(-1)
                    Z[jump_mask] = eigvecs_total[:, outcomes].T.to(torch.complex64)

        final_states = Z @ proj_measure.T
        p_finals = final_states.norm(dim=-1) ** 2
        return p_finals.mean().item()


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

    print("Chargement de quelques phrases SST-2...")
    sst2 = load_dataset("stanfordnlp/sst2")
    sentences = [sst2["validation"][i]["sentence"] for i in range(N_SENTENCES)]

    layer0 = model.layers[0]
    dt_small = DT_TAU_RELAX / N_SUBSTEPS_RELAX
    generator = torch.Generator().manual_seed(SEED)

    results = []
    for sentence in sentences:
        enc = tokenizer(sentence, return_tensors="pt")
        input_ids = enc["input_ids"]
        with torch.no_grad():
            x_real, x_imag = embeddings(input_ids)
        num_tokens = input_ids.shape[1]

        w_att, w_ffn = build_layer_operators(layer0, x_real, x_imag)
        w_total = w_att + w_ffn
        _, eigvecs_att = torch.linalg.eigh(w_att)
        eigvals_total, eigvecs_total = torch.linalg.eigh(w_total)
        proj_a = dominant_eigenvector_projector(eigvecs_att)
        proj_b = shared_ffn_attractor_projector(w_ffn, num_tokens, D_MODEL)

        z0 = torch.complex(x_real[0], x_imag[0]).reshape(-1).to(torch.complex64)
        z0 = z0 / z0.norm()
        u_small = torch.linalg.matrix_exp(-1j * w_total * dt_small)

        state_a = proj_a @ z0
        state_b = proj_b @ z0

        label = sentence[:38] + ".." if len(sentence) > 40 else sentence
        print(f"\n=== {label} ===")
        print(f"{'K_ana':>8}  {'K_ana·Δτ':>10}  {'P(A→B)':>12}  {'P(B→A)':>12}  {'ΔP':>12}")
        sentence_result = {"sentence": sentence, "points": []}
        for k_ana in K_ANA_GRID:
            mean_ab = relax_and_measure_batched(state_a, eigvecs_total, proj_b, k_ana, dt_small, N_SUBSTEPS_RELAX, u_small, M_TRAJECTORIES, generator)
            mean_ba = relax_and_measure_batched(state_b, eigvecs_total, proj_a, k_ana, dt_small, N_SUBSTEPS_RELAX, u_small, M_TRAJECTORIES, generator)
            delta_p = abs(mean_ab - mean_ba)
            print(f"{k_ana:>8.2f}  {k_ana*DT_TAU_RELAX:>10.2f}  {mean_ab:>12.4e}  {mean_ba:>12.4e}  {delta_p:>12.4e}")
            sentence_result["points"].append({
                "k_ana": k_ana,
                "k_ana_dtau": k_ana * DT_TAU_RELAX,
                "p_a_to_b": mean_ab,
                "p_b_to_a": mean_ba,
                "delta_p": delta_p,
            })
        results.append(sentence_result)

    out_path = Path(__file__).parent.parent / "docs" / "results" / "order_effect_kana_sweep_2026-09-27.json"
    out_path.write_text(json.dumps({
        "checkpoint": args.checkpoint,
        "n_sentences": N_SENTENCES,
        "k_ana_grid": K_ANA_GRID,
        "dt_tau_relax": DT_TAU_RELAX,
        "n_substeps_relax": N_SUBSTEPS_RELAX,
        "m_trajectories": M_TRAJECTORIES,
        "seed": SEED,
        "status": "exploratoire, pas un protocole confirmatoire (cf. docstring du script)",
        "results": results,
    }, indent=2))
    print(f"\nRésultat archivé : {out_path}")


if __name__ == "__main__":
    main()

