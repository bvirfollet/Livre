"""Calibrage rapide avant l'entraînement de l'interface (2026-09-28) —
mesure le coût réel (temps, taux de collapse effectif) sur un petit
échantillon du corpus WikiText-2 déjà utilisé en Phase 2, restreint à
`T≤20` (plafond pragmatique acté avec Bertrand le 2026-09-28 — le mur
cubique de `eigh` sur `T·d_model` rend le contexte long impraticable
avec cette construction, cf. `docs/TODO.md`, requalification `κ_i`).

Aucun entraînement ici — juste la mesure de coût nécessaire avant de
committer à un run complet (leçon des essais précédents de cette
session, cf. `docs/DevPlan.md`).
"""

import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from transformers import BertTokenizer

from run_order_effect_validation import D_MODEL, D_FF, MAX_POSITION, NORM_EPS, NUM_HEADS, NUM_LAYERS, TYPE_VOCAB_SIZE, VOCAB_SIZE, build_layer_operators
from train_mlm_wikitext import MLMHead, N_BOOTSTRAP_SENTENCES, load_wikitext_lines, mask_tokens
from src.hermitian.cross_attention import HermitianCrossAttention
from src.hermitian.embeddings import HermitianEmbeddings
from src.hermitian.layer import HermitianBertModel
from src.hermitian.norm import HermitianLayerNorm

HERMITIAN_MLM_CHECKPOINT = "docs/results/trained_mlm_bichannel_2026-09-27.pt"
T_MAX = 20
N_SAMPLE = 25
K0, GAMMA = 1.0, 4.0
DT_TOTAL = 20.0
ALPHA, DELTA, DT_MAX = 0.05, 1e-6, 2.0
MASK_SEED = 4747
SEED = 9191


def r_cross_token(z, num_tokens, d_model):
    def order_parameter(v):
        return v.sum().abs().item() / v.abs().sum().item()
    z_tokens = z.reshape(num_tokens, d_model)
    return torch.tensor([order_parameter(z_tokens[:, k]) for k in range(d_model)]).mean().item()


def run_adaptive_collapse(z0, eigvals, eigvecs, T, generator):
    def apply_phase(z, dt):
        c = eigvecs.conj().T @ z
        c = c * torch.exp(-1j * eigvals * dt)
        return eigvecs @ c

    z = z0.clone()
    t_elapsed, n_evals = 0.0, 0
    while t_elapsed < DT_TOTAL:
        r = r_cross_token(z, T, D_MODEL)
        rate = K0 * (r**GAMMA)
        dt_adapt = min(DT_MAX, ALPHA / (rate + DELTA))
        z = apply_phase(z, dt_adapt)
        n_evals += 1
        t_elapsed += dt_adapt
        r_after = r_cross_token(z, T, D_MODEL)
        rate_after = K0 * (r_after**GAMMA)
        p_jump = 1.0 - math.exp(-rate_after * dt_adapt) if rate_after > 0 else 0.0
        if p_jump > 0 and torch.rand((), generator=generator).item() < p_jump:
            proj_env = eigvecs.conj().T @ z
            probs = (proj_env.abs() ** 2)
            probs = probs / probs.sum()
            outcome = torch.multinomial(probs, 1, generator=generator).item()
            return eigvecs[:, outcome], n_evals, t_elapsed
    return None, n_evals, None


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

    print(f"Recherche de {N_SAMPLE} lignes WikiText-2 avec T<={T_MAX}...")
    mask_generator = torch.Generator().manual_seed(MASK_SEED)
    generator = torch.Generator().manual_seed(SEED)

    candidates = load_wikitext_lines(400, offset=N_BOOTSTRAP_SENTENCES)  # pioche large, filtre ensuite
    examples = []
    for line in candidates:
        enc = tokenizer(line, return_tensors="pt", truncation=True, max_length=64)
        T = enc["input_ids"].shape[1]
        if T <= T_MAX:
            input_ids, labels, _ = mask_tokens(enc["input_ids"], tokenizer, mask_generator)
            mask_positions = (labels[0] != -100).nonzero(as_tuple=True)[0]
            examples.append((input_ids, labels, mask_positions[0].item(), T))
        if len(examples) >= N_SAMPLE:
            break
    print(f"{len(examples)} exemples retenus (sur {len(candidates)} lignes explorées).\n")

    n_collapse, n_timeout = 0, 0
    t_eigh_total, t_dynamics_total, t_forward_total = 0.0, 0.0, 0.0
    losses = []

    for input_ids, labels, mask_pos, T in examples:
        with torch.no_grad():
            x_real, x_imag = embeddings(input_ids)
        w_att, w_ffn = build_layer_operators(layer0, x_real, x_imag)
        w_total = w_att + w_ffn

        t0 = time.perf_counter()
        eigvals, eigvecs = torch.linalg.eigh(w_total)
        t_eigh_total += time.perf_counter() - t0

        z0 = torch.complex(x_real[0], x_imag[0]).reshape(-1).to(torch.complex64)
        z0 = z0 / z0.norm()

        t0 = time.perf_counter()
        z_final, n_evals, t_collapse = run_adaptive_collapse(z0, eigvals, eigvecs, T, generator)
        t_dynamics_total += time.perf_counter() - t0

        if z_final is None:
            n_timeout += 1
            continue
        n_collapse += 1

        t0 = time.perf_counter()
        mem = z_final.detach().reshape(T, D_MODEL)
        mem_real, mem_imag = mem.real.unsqueeze(0), mem.imag.unsqueeze(0)
        query_real = mem_real[:, mask_pos:mask_pos + 1, :]
        query_imag = mem_imag[:, mask_pos:mask_pos + 1, :]
        out_real, out_imag = cross_attn(query_real, query_imag, mem_real, mem_imag)
        with torch.no_grad():
            logits = head(out_real[:, 0, :], out_imag[:, 0, :])
        loss = torch.nn.functional.cross_entropy(logits, labels[0, mask_pos:mask_pos + 1])
        losses.append(loss.item())
        t_forward_total += time.perf_counter() - t0

    n_total = len(examples)
    print(f"Collapse : {n_collapse}/{n_total} ({100*n_collapse/n_total:.0f}%)  "
          f"Timeout : {n_timeout}/{n_total} ({100*n_timeout/n_total:.0f}%)\n")
    print(f"Temps moyen par exemple : eigh={t_eigh_total/n_total*1000:.1f}ms  "
          f"dynamique adaptative={t_dynamics_total/n_total*1000:.1f}ms  "
          f"cross-attn+tête={t_forward_total/max(n_collapse,1)*1000:.1f}ms")
    total_per_example = (t_eigh_total + t_dynamics_total + t_forward_total) / n_total
    print(f"Total ~{total_per_example*1000:.1f}ms/exemple  "
          f"-> {total_per_example*1000*6:.0f}s estimés pour 1000 lignes x 6 epochs (sonde+fine-tune)")
    if losses:
        print(f"Perte moyenne (tête non entraînée sur cette entrée) : {sum(losses)/len(losses):.3f}  "
              f"(référence : ln({VOCAB_SIZE})={math.log(VOCAB_SIZE):.3f})")


if __name__ == "__main__":
    main()
