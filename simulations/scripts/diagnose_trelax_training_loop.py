"""Inspection directe de la boucle d'entraînement (2026-10-09, proposée par
Gémini) -- au premier batch (epoch 0), compare t_relax=0.5 vs t_relax=1.0 :
  1. Composantes de la perte (L_born, L_var, L_cov) -- VICReg écrase-t-il
     le gradient de Born ?
  2. Entropie des logits de cross-attention (softmax(Q_pos K_mem^T/sqrt(d)))
     -- la query de position est fixe (t=0 implicite), mem a tourné de
     `t_relax` -- hypothèse : décorrélation totale -> attention plate
     (entropie max) -> gradient sémantique nul dès l'initialisation.
  3. Norme du gradient sur les paramètres de cross_attn après backward.

PORTÉE: diagnostic ponctuel (premier batch, poids fraîchement initialisés,
  même graine que train_one_config_harmonic_vicreg) -- ne remplace pas un
  entraînement complet, cherche un signal qualitatif net avant d'en lancer un.
"""
import math
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, "scripts")
import train_cross_attention_interface as M


def compute_attention_entropy(cross_attn, query_real, query_imag, mem_real, mem_imag):
    """Réplique le calcul interne de HermitianCrossAttention.forward
    jusqu'aux poids d'attention, pour mesurer leur entropie (cf.
    src/hermitian/cross_attention.py)."""
    q_r, q_i = cross_attn._split_heads(*cross_attn.q_proj(query_real, query_imag))
    k_r, k_i = cross_attn._split_heads(*cross_attn.k_proj(mem_real, mem_imag))
    scale = cross_attn.head_dim ** 0.5
    s_real = (torch.matmul(q_r, k_r.transpose(-2, -1)) + torch.matmul(q_i, k_i.transpose(-2, -1))) / scale
    attn_weights = F.softmax(s_real, dim=-1)  # (B, H, 1, T_enc)
    p = attn_weights.clamp(min=1e-20)
    entropy = -(p * p.log()).sum(dim=-1)  # (B, H, 1)
    max_entropy = math.log(mem_real.shape[1])
    return entropy.mean().item(), max_entropy, attn_weights.detach()


def run_one_batch(train_cached, mask_token_id, word_emb_real, word_emb_imag, t_relax, batch_size=32, seed=M.CROSS_ATTN_SEED):
    torch.manual_seed(seed)
    cross_attn = M.HermitianCrossAttention(M.D_MODEL, M.NUM_HEADS, dropout=M.DROPOUT)
    interface_norm = M.HermitianLayerNorm(M.D_MODEL, eps=M.NORM_EPS)
    trainable_params = list(cross_attn.parameters()) + list(interface_norm.parameters())
    optimizer = torch.optim.AdamW(trainable_params, lr=M.LR, weight_decay=M.WEIGHT_DECAY)

    batch = train_cached[:batch_size]
    z_out_list, loss_born_list, entropies = [], [], []
    for ex in batch:
        z_final = M.deterministic_relax_projection(ex["eigvals"], ex["eigvecs"], ex["z0"], t_relax)
        mem = z_final.detach().reshape(ex["T"], M.D_MODEL)
        raw_token_norm = mem.norm(dim=-1, keepdim=True)
        has_signal = raw_token_norm > 1e-4
        mem = torch.where(has_signal, mem / raw_token_norm.clamp(min=1e-8), torch.zeros_like(mem))
        mem_real, mem_imag = mem.real.unsqueeze(0), mem.imag.unsqueeze(0)
        query_real = ex["pos_query"].real.reshape(1, 1, M.D_MODEL)
        query_imag = ex["pos_query"].imag.reshape(1, 1, M.D_MODEL)

        ent, max_ent, _ = compute_attention_entropy(cross_attn, query_real, query_imag, mem_real, mem_imag)
        entropies.append(ent)

        out_real, out_imag = cross_attn(query_real, query_imag, mem_real, mem_imag)
        norm_real, norm_imag = interface_norm(out_real[:, 0, :], out_imag[:, 0, :])

        excluded = {ex["label_id"], mask_token_id}
        neg_indices = []
        while len(neg_indices) < M.N_NEG:
            cand = torch.randint(0, word_emb_real.shape[0], (1,)).item()
            if cand not in excluded:
                neg_indices.append(cand)
        neg_indices = torch.tensor(neg_indices)
        loss_born = M.resonance_harmonic_loss(norm_real, norm_imag, ex["label_id"], neg_indices, word_emb_real, word_emb_imag)

        z_out_list.append(torch.complex(norm_real[0], norm_imag[0]))
        loss_born_list.append(loss_born)

    Z = torch.stack(z_out_list)
    loss_born_mean = torch.stack(loss_born_list).mean()
    l_var, l_cov = M.vicreg_terms(Z, gamma=M.VICREG_GAMMA)
    loss_total = loss_born_mean + M.LAMBDA_VAR * l_var + M.LAMBDA_COV * l_cov

    optimizer.zero_grad()
    loss_total.backward()
    grad_norm_cross_attn = sum(p.grad.norm().item() ** 2 for p in cross_attn.parameters() if p.grad is not None) ** 0.5
    grad_norm_norm = sum(p.grad.norm().item() ** 2 for p in interface_norm.parameters() if p.grad is not None) ** 0.5

    return {
        "L_born": loss_born_mean.item(),
        "L_var": l_var.item(),
        "L_cov": l_cov.item(),
        "L_total": loss_total.item(),
        "entropy_mean": sum(entropies) / len(entropies),
        "max_entropy": max_ent,
        "grad_norm_cross_attn": grad_norm_cross_attn,
        "grad_norm_interface_norm": grad_norm_norm,
    }


def main():
    cache = torch.load("docs/results/cache_examples_lexphase_full_n4000.pt")
    train_cached = cache["train_cached"]

    checkpoint = torch.load(M.HERMITIAN_MLM_CHECKPOINT, map_location="cpu")
    from transformers import BertTokenizer
    tokenizer = BertTokenizer.from_pretrained("prajjwal1/bert-tiny")
    embeddings = M.HermitianEmbeddings(vocab_size=M.VOCAB_SIZE, d_model=M.D_MODEL, max_position_embeddings=M.MAX_POSITION,
                                        type_vocab_size=M.TYPE_VOCAB_SIZE, norm_cls=M.HermitianLayerNorm, norm_eps=M.NORM_EPS)
    embeddings.load_state_dict(checkpoint["embeddings"])
    for p in embeddings.parameters():
        p.requires_grad_(False)
    mask_token_id = tokenizer.mask_token_id
    word_emb_real = embeddings.word_embeddings_real.weight
    word_emb_imag = embeddings.word_embeddings_imag.weight

    print(f"{'t_relax':>8}  {'L_born':>8}  {'L_var':>8}  {'L_cov':>8}  {'L_total':>8}  "
          f"{'entropie':>9}  {'entropie/max':>12}  {'||grad cross_attn||':>20}  {'||grad norm||':>13}")
    for t_relax in (0.5, 1.0):
        r = run_one_batch(train_cached, mask_token_id, word_emb_real, word_emb_imag, t_relax)
        print(f"{t_relax:>8.1f}  {r['L_born']:>8.4f}  {r['L_var']:>8.4f}  {r['L_cov']:>8.4f}  {r['L_total']:>8.4f}  "
              f"{r['entropy_mean']:>9.4f}  {r['entropy_mean']/r['max_entropy']:>12.4f}  "
              f"{r['grad_norm_cross_attn']:>20.6f}  {r['grad_norm_interface_norm']:>13.6f}")


if __name__ == "__main__":
    main()
