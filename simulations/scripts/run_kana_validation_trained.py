"""Validation du régime `Y` seul (unitaire pur, `K_ana=0`) puis
modulation de `K_ana`, sur un réseau **réellement entraîné** — répond
au TODO en attente depuis le 2026-09-22 (« requalifier tous les signaux
endogènes... sur un réseau ayant véritablement appris »), rendu
possible par le pipeline distillation+fine-tuning SST-2 (2026-09-25).

Nécessite un checkpoint sauvegardé via :
  python scripts/train_full_model_sst2.py --structured-embeddings \
      --save-checkpoint docs/results/trained_backbone_2026-09-25.pt

Construction : `W_att`/`W_ffn` (bloc-diagonaux par token, une base par
position, cf. `explore_attention_ffn_commutator.py`) à partir des VRAIS
poids entraînés (`k_proj`, `fc1` de la couche 0) évalués sur une VRAIE
phrase SST-2 — pas des motifs synthétiques. État initial `z0` = le
plongement réel du réseau pour cette phrase (pas un vecteur propre
choisi à la main).

**Piège évité** (même piège que `ΔE²`, déjà documenté dans
`docs/DevPlan.md`, et le premier essai `a_rel` avant sa correction) :
mesurer l'entropie de participation dans la base propre de
`W_total=W_att+W_ffn` serait gelée par construction — le générateur
commute avec ses propres modes propres, aucune dynamique n'y est
observable. **Base retenue : vecteurs propres de `W_att` seul** (la
structure d'attracteurs de l'attention réellement apprise) — non
triviale car `[W_att,W_ffn]≠0` (déjà vérifié le 2026-09-22,
`‖[W_att,W_ffn]‖=104,5`), donc l'entropie y évolue réellement sous la
dynamique complète `W_total`.

Statut : exploratoire, pas un protocole confirmatoire.
"""

import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from transformers import BertTokenizer

from src.hermitian.embeddings import HermitianEmbeddings
from src.hermitian.layer import HermitianBertModel
from src.hermitian.norm import HermitianLayerNorm

D_MODEL, NUM_HEADS, D_FF, NUM_LAYERS = 128, 2, 512, 2
NORM_EPS = 1e-12
VOCAB_SIZE, MAX_POSITION, TYPE_VOCAB_SIZE = 30522, 512, 2

SENTENCE = "the movie was surprisingly touching and beautifully written."
DT_TOTAL = 20.0
N_SUBSTEPS = 400
K_ANA_GRID = [0.0, 0.5, 2.0, 10.0]
M_TRAJECTORIES = 100
SEED = 3141


def build_layer_operators(layer, x_real, x_imag):
    """W_att/W_ffn bloc-diagonaux par token, depuis les VRAIS poids
    entraînés (k_proj, fc1) de `layer`, évalués sur l'entrée réelle
    (x_real, x_imag) — pas des motifs synthétiques."""
    with torch.no_grad():
        k_r, k_i = layer.attention.k_proj(x_real, x_imag)
    T = k_r.shape[1]
    k = torch.complex(k_r[0], k_i[0]).to(torch.complex64)  # (T, d_model)
    embed_dim = T * D_MODEL

    w_att = torch.zeros(embed_dim, embed_dim, dtype=torch.complex64)
    for t in range(T):
        kt = k[t]
        w_att[t * D_MODEL:(t + 1) * D_MODEL, t * D_MODEL:(t + 1) * D_MODEL] = torch.outer(kt, kt.conj())

    w1 = torch.complex(
        layer.ffn.fc1.fc_real.weight.detach(), layer.ffn.fc1.fc_imag.weight.detach()
    ).to(torch.complex64)  # (d_ff, d_model)
    block_ffn = w1.conj().T @ w1  # (d_model, d_model)
    w_ffn = torch.zeros(embed_dim, embed_dim, dtype=torch.complex64)
    for t in range(T):
        w_ffn[t * D_MODEL:(t + 1) * D_MODEL, t * D_MODEL:(t + 1) * D_MODEL] = block_ffn

    return w_att, w_ffn, T


def participation_entropy(z: torch.Tensor, eigvecs: torch.Tensor) -> float:
    overlaps = (eigvecs.conj().T @ z).abs() ** 2
    overlaps = overlaps / overlaps.sum()
    overlaps = overlaps.clamp_min(1e-18)
    return -(overlaps * overlaps.log()).sum().item()


def run_unitary_only(u_small, z0, eigvecs_att):
    z = z0.clone()
    trace = []
    with torch.no_grad():
        for _ in range(N_SUBSTEPS):
            z = u_small @ z
            trace.append(participation_entropy(z, eigvecs_att))
    return trace


def run_with_collapse(u_small, z0, eigvecs_att, k_ana, dt_small, generator):
    z = z0.clone()
    trace = []
    p_jump = 1.0 - math.exp(-k_ana * dt_small) if k_ana > 0 else 0.0
    with torch.no_grad():
        for _ in range(N_SUBSTEPS):
            z = u_small @ z
            if p_jump > 0 and torch.rand((), generator=generator).item() < p_jump:
                probs = (eigvecs_att.conj().T @ z).abs() ** 2
                probs = probs / probs.sum()
                outcome = torch.multinomial(probs, 1, generator=generator).item()
                z = eigvecs_att[:, outcome].clone().to(torch.complex64)
            trace.append(participation_entropy(z, eigvecs_att))
    return trace[-1]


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

    enc = tokenizer(SENTENCE, return_tensors="pt")
    input_ids = enc["input_ids"]
    with torch.no_grad():
        x_real, x_imag = embeddings(input_ids)

    layer0 = model.layers[0]
    w_att, w_ffn, T = build_layer_operators(layer0, x_real, x_imag)
    w_total = w_att + w_ffn
    embed_dim = T * D_MODEL
    print(f"Phrase : {T} tokens, embed_dim={embed_dim}")

    comm_norm = (w_ffn @ w_att - w_att @ w_ffn).norm().item()
    print(f"‖[W_att,W_ffn]‖ = {comm_norm:.2f} (garde-fou : doit être ≠0)")

    eigvals_att, eigvecs_att = torch.linalg.eigh(w_att)

    z0 = torch.complex(x_real[0], x_imag[0]).reshape(-1).to(torch.complex64)
    z0 = z0 / z0.norm()

    dt_small = DT_TOTAL / N_SUBSTEPS
    u_small = torch.linalg.matrix_exp(-1j * w_total * dt_small)

    print(f"\n--- Régime Y seul (K_ana=0), trajectoire déterministe, {N_SUBSTEPS} sous-pas ---")
    trace = run_unitary_only(u_small, z0, eigvecs_att)
    s_max = math.log(embed_dim)
    print(f"S(0)={trace[0]:.4f}  S(fin)={trace[-1]:.4f}  max atteint={max(trace):.4f}  "
          f"(maximum théorique ln({embed_dim})={s_max:.4f})")
    plateau = trace[len(trace) // 2:]
    print(f"Plateau (seconde moitié) : moyenne={sum(plateau)/len(plateau):.4f}  "
          f"min={min(plateau):.4f}  max={max(plateau):.4f}")

    print(f"\n--- Modulation de K_ana (mesure/collapse répété, {M_TRAJECTORIES} trajectoires par valeur) ---")
    generator = torch.Generator().manual_seed(SEED)
    print(f"{'K_ana':>8}  {'<S finale>':>12}  {'écart-type':>12}")
    for k_ana in K_ANA_GRID:
        finals = [run_with_collapse(u_small, z0, eigvecs_att, k_ana, dt_small, generator)
                   for _ in range(M_TRAJECTORIES if k_ana > 0 else 1)]
        mean_s = sum(finals) / len(finals)
        std_s = (sum((f - mean_s) ** 2 for f in finals) / len(finals)) ** 0.5
        print(f"{k_ana:>8.1f}  {mean_s:>12.4f}  {std_s:>12.4f}")


if __name__ == "__main__":
    main()
