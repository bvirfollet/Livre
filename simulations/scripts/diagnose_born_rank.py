"""Diagnostic (2026-10-01) — rang de Born / Top-K de la cible masquée.

Point de départ : v12/v13/v14 plafonnent et régressent en accuracy top-1
malgré une dégénérescence sémantique corrigée (cf. docs/DevPlan.md). Gémini
suggère que l'évaluation argmax/cross-entropy standard traite une sortie
en superposition comme une faute, masquant un signal réel. Ce script ne
change RIEN à l'entraînement — il mesure, sur les checkpoints déjà
entraînés, où la bonne réponse atterrit réellement dans le spectre de
recouvrement de Born |<w_k|z>|^2, indépendamment de l'argmax.

PORTÉE: diagnostic pur (aucun gradient, aucune ré-écriture de checkpoint).
  Jeu de validation commun fixé (WikiText-2, offset=SEARCH_OFFSET, N_VAL),
  construit une seule fois avec le générateur dense (v12/v13/v14 seulement
  — v9/v11 utilisaient le générateur bloc-diagonal, régime différent, hors
  périmètre de ce script).
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from transformers import BertTokenizer

from run_order_effect_validation import D_MODEL, D_FF, MAX_POSITION, NORM_EPS, NUM_HEADS, NUM_LAYERS, TYPE_VOCAB_SIZE, VOCAB_SIZE
from src.hermitian.cross_attention import HermitianCrossAttention
from src.hermitian.embeddings import HermitianEmbeddings
from src.hermitian.layer import HermitianBertModel
from src.hermitian.norm import HermitianLayerNorm
from train_cross_attention_interface import (
    DROPOUT, HERMITIAN_MLM_CHECKPOINT, N_VAL, SEARCH_OFFSET, K_MODES,
    bichannel_hermitian_logits, build_cached_examples, superposed_mode_projection,
)

# ATTENTION (2026-10-03) : ce script construit UN SEUL squelette partagé
# (embeddings/layer0 depuis HERMITIAN_MLM_CHECKPOINT) pour évaluer tous
# les checkpoints ci-dessous -- valide uniquement si chaque checkpoint a
# été entraîné sur CE MÊME squelette. v12-v19 ont été entraînés sur
# l'ancien squelette (theta_max=pi/10, multiplicatif) ; HERMITIAN_MLM_CHECKPOINT
# pointe maintenant vers v20b (theta_max=90deg, direction indépendante,
# cf. docs/DevPlan.md du 2026-10-03). Les évaluer ensemble donnerait un
# résultat invalide (interface entraînée sur un squelette, évaluée sur un
# autre). Restreint à v21 (seul checkpoint entraîné sur le squelette
# actuel) tant qu'un second squelette de référence n'est pas rechargé.
CHECKPOINTS = {
    "v21 (direction de phase indépendante)": "docs/results/trained_cross_attention_v21_independent_phase_best.pt",
    "v22c (harmonique + VICReg, lambda_var=0.3)": "docs/results/trained_cross_attention_v22c_harmonic_vicreg_best.pt",
    "v24 (cross-entropy + VICReg)": "docs/results/trained_cross_attention_v24_crossentropy_vicreg_best.pt",
    "v25 (harmonique + VICReg + sommeil corrigé)": "docs/results/trained_cross_attention_v25_sleep_corrige_best.pt",
}


def compute_chladni_metrics(norm_real, norm_imag, label, word_emb_real, word_emb_imag, tau=2.5):
    """Sonde passive (2026-10-01, proposition Gémini — cf. contribution
    `Dark_knowledge_Chaldni`) : teste si la régularité de phase corrèle avec
    la qualité du checkpoint. Hypothèse Chladni NON établie sur l'architecture
    réelle (cf. docs/TODO.md, seul un Hopfield-jouet N=4 symétrique a été
    testé) — ce script la teste, il ne la confirme pas a priori.

    PORTÉE: diagnostic passif, aucun gradient. `loss_valley` seul (pas de
      notion d'adjacence, juste la distance géodésique au target) — fiable.
    INVALIDE_SI: `loss_smooth` ici suppose que les indices adjacents de
      `D_MODEL` sont physiquement adjacents (grille spatiale) — rien dans
      l'architecture ne garantit cet ordre, c'est un ordre de features
      arbitraire. **Invalidé empiriquement le 2026-10-02** (aucune
      corrélation avec la qualité du checkpoint, pas d'explosion à τ=50)
      — conservé seulement pour archive/comparaison, remplacé par
      `compute_chladni_smoothness_token_axis` ci-dessous.
    """
    w_tgt_re = word_emb_real[label].unsqueeze(0)
    w_tgt_im = word_emb_imag[label].unsqueeze(0)
    proj_re = (norm_real * w_tgt_re + norm_imag * w_tgt_im).sum(dim=-1)
    proj_im = (norm_real * w_tgt_im - norm_imag * w_tgt_re).sum(dim=-1)
    amp = torch.sqrt(proj_re**2 + proj_im**2 + 1e-8)
    cos_delta_theta = proj_re / amp
    loss_valley = -torch.log(torch.clamp((1.0 + cos_delta_theta) / 2.0, min=1e-7)) / tau
    diff_phase = norm_real[:, 1:] * norm_real[:, :-1] + norm_imag[:, 1:] * norm_imag[:, :-1]
    loss_smooth_dmodel_axis = (1.0 - diff_phase).mean()
    return loss_valley.item(), loss_smooth_dmodel_axis.item()


def extract_cross_attn_weights(cross_attn, query_real, query_imag, mem_real, mem_imag):
    """Correction (2026-10-02, bug trouvé par Bertrand sur le run initial) :
    la première version de `compute_chladni_smoothness_token_axis` mesurait
    `mem` — le profil de mémoire AVANT `cross_attn`, qui ne dépend que du
    squelette gelé et du cache de validation, jamais des poids entraînés
    (`q_proj`/`k_proj`/`v_proj` de `cross_attn`). Résultat : valeur identique
    bit pour bit sur les 11 checkpoints testés, aucune information.

    Ici on réplique le calcul interne de `HermitianCrossAttention.forward`
    jusqu'à `attn_weights` (sans le reste du forward) — c'est la seule
    quantité qui (a) dépend réellement des poids appris et (b) porte un
    vrai profil sur l'axe `T` (positions de token), analogue direct du
    "où l'attention concentre le signal" après apprentissage.

    PORTÉE: lecture seule des sous-modules de `cross_attn` (`q_proj`,
      `k_proj`, `_split_heads`) — reproduit exactement le calcul de
      `cross_attention.py` jusqu'à la ligne `attn_weights = softmax(...)`.
    INVALIDE_SI: la formule interne de `HermitianCrossAttention.forward`
      change (ex. ajout d'un terme au score, changement de `scale`) sans
      mettre à jour cette fonction en miroir.
    """
    q_r, q_i = cross_attn._split_heads(*cross_attn.q_proj(query_real, query_imag))
    k_r, k_i = cross_attn._split_heads(*cross_attn.k_proj(mem_real, mem_imag))
    scale = cross_attn.head_dim ** 0.5
    s_real = (torch.matmul(q_r, k_r.transpose(-2, -1)) + torch.matmul(q_i, k_i.transpose(-2, -1))) / scale
    return torch.softmax(s_real, dim=-1)  # (1, num_heads, 1, T)


def compute_chladni_smoothness_token_axis(token_norms):
    """Correction (2026-10-02, demande de Bertrand après l'invalidation du
    2026-10-02) : la sonde précédente mesurait une courbure le long des
    dimensions de `D_MODEL` (features, ordre arbitraire). Ici, l'axe utilisé
    est celui des POSITIONS DE TOKEN (`T`) — le seul axe de l'architecture
    qui porte un véritable couplage spatial : `build_dense_attention_generator`
    construit `H_scores` comme une matrice `T×T`, donc les positions
    adjacentes dans la phrase sont de vrais voisins au sens du générateur,
    contrairement aux indices de `D_MODEL`. `token_norms` est le profil
    d'amplitude par token AVANT la cross-attention (`mem.norm(dim=-1)`,
    T valeurs) — l'analogue direct du sable qui s'accumule sur les lignes
    nodales : une vraie structure d'interférence devrait produire un
    profil qui varie progressivement (creux/crêtes), pas un bruit haute
    fréquence token-à-token.

    PORTÉE: mesure de courbure discrète (laplacien 1D) du profil d'amplitude
      par token, normalisée par l'amplitude moyenne pour rester comparable
      entre phrases de longueurs/échelles différentes.
    INVALIDE_SI: `T<3` (pas de point intérieur pour calculer une courbure) —
      retourne `None` dans ce cas, à exclure de la moyenne.
    """
    T = token_norms.shape[0]
    if T < 3:
        return None
    mean_amp = token_norms.mean().clamp(min=1e-8)
    curvature = (token_norms[2:] - 2 * token_norms[1:-1] + token_norms[:-2])
    return ((curvature / mean_amp) ** 2).mean().item()


def evaluate_checkpoint(path, val_cached, embeddings, layer0, word_emb_real, word_emb_imag, mask_token_id):
    ckpt = torch.load(path, map_location="cpu")
    cross_attn = HermitianCrossAttention(D_MODEL, NUM_HEADS, dropout=DROPOUT)
    cross_attn.load_state_dict(ckpt["cross_attn"])
    cross_attn.eval()
    interface_norm = HermitianLayerNorm(D_MODEL, eps=NORM_EPS)
    interface_norm.load_state_dict(ckpt["interface_norm"])
    interface_norm.eval()
    alpha, beta = ckpt["alpha"], ckpt["beta"]

    ranks_born, ranks_logits = [], []
    chladni_valleys, chladni_smooths, chladni_smooths_token_axis = [], [], []
    top1 = top10 = top50 = 0
    n = 0
    for ex in val_cached:
        z_final = superposed_mode_projection(ex["eigvecs"], ex["z0"], K_MODES)
        mem = z_final.detach().reshape(ex["T"], D_MODEL)
        raw_token_norm = mem.norm(dim=-1, keepdim=True)
        has_signal = raw_token_norm > 1e-4
        mem = torch.where(has_signal, mem / raw_token_norm.clamp(min=1e-8), torch.zeros_like(mem))
        mem_real, mem_imag = mem.real.unsqueeze(0), mem.imag.unsqueeze(0)
        query_real = ex["pos_query"].real.reshape(1, 1, D_MODEL)
        query_imag = ex["pos_query"].imag.reshape(1, 1, D_MODEL)

        with torch.no_grad():
            attn_weights = extract_cross_attn_weights(cross_attn, query_real, query_imag, mem_real, mem_imag)
            attn_profile = attn_weights[0, :, 0, :].mean(dim=0)  # moyenne sur les têtes -> (T,)
            smoothness_token_axis = compute_chladni_smoothness_token_axis(attn_profile)
            if smoothness_token_axis is not None:
                chladni_smooths_token_axis.append(smoothness_token_axis)

            out_real, out_imag = cross_attn(query_real, query_imag, mem_real, mem_imag)
            norm_real, norm_imag = interface_norm(out_real[:, 0, :], out_imag[:, 0, :])

            proj_re = norm_real @ word_emb_real.T + norm_imag @ word_emb_imag.T
            proj_im = norm_real @ word_emb_imag.T - norm_imag @ word_emb_real.T
            amplitude = torch.sqrt(proj_re**2 + proj_im**2 + 1e-8)
            born = amplitude**2  # |<w_k|z>|^2, non normalisé (normalisation inutile pour un rang)
            born[:, mask_token_id] = -1.0

            logits = bichannel_hermitian_logits(norm_real, norm_imag, word_emb_real, word_emb_imag,
                                                 torch.tensor(alpha), torch.tensor(beta))
            logits[:, mask_token_id] = -1e9

        label = ex["label_id"]
        rank_born = (born[0] > born[0, label]).sum().item()  # 0 = argmax exact
        rank_logits = (logits[0] > logits[0, label]).sum().item()
        ranks_born.append(rank_born)
        ranks_logits.append(rank_logits)
        top1 += int(rank_logits == 0)
        top10 += int(rank_logits < 10)
        top50 += int(rank_logits < 50)
        n += 1

        with torch.no_grad():
            loss_valley, loss_smooth = compute_chladni_metrics(norm_real, norm_imag, label, word_emb_real, word_emb_imag)
        chladni_valleys.append(loss_valley)
        chladni_smooths.append(loss_smooth)

    ranks_born_t = torch.tensor(ranks_born, dtype=torch.float32)
    ranks_logits_t = torch.tensor(ranks_logits, dtype=torch.float32)
    valleys_t = torch.tensor(chladni_valleys)
    smooths_t = torch.tensor(chladni_smooths)
    smooths_token_t = torch.tensor(chladni_smooths_token_axis) if chladni_smooths_token_axis else None
    print(f"\n=== {path} ===")
    print(f"  n={n} (vocab={VOCAB_SIZE})")
    print(f"  Rang médian (Born |<w_k|z>|^2)     : {ranks_born_t.median():.0f}  (moyenne {ranks_born_t.mean():.1f})")
    print(f"  Rang médian (logits bicanal appris) : {ranks_logits_t.median():.0f}  (moyenne {ranks_logits_t.mean():.1f})")
    print(f"  Top-1={top1/n:.4f}  Top-10={top10/n:.4f}  Top-50={top50/n:.4f}  (sur logits bicanal)")
    print(f"  [Chladni] loss_valley : moyenne={valleys_t.mean():.4f}  std={valleys_t.std():.4f}")
    print(f"  [Chladni] loss_smooth (axe D_MODEL, INVALIDÉ 2026-10-02) : moyenne={smooths_t.mean():.4f}  std={smooths_t.std():.4f}")
    if smooths_token_t is not None:
        print(f"  [Chladni] courbure axe TOKEN (corrigé 2026-10-02, n={len(chladni_smooths_token_axis)}) : "
              f"moyenne={smooths_token_t.mean():.4f}  médiane={smooths_token_t.median():.4f}  std={smooths_token_t.std():.4f}")


def main():
    checkpoint = torch.load(HERMITIAN_MLM_CHECKPOINT, map_location="cpu")
    tokenizer = BertTokenizer.from_pretrained("prajjwal1/bert-tiny")
    embeddings = HermitianEmbeddings(
        vocab_size=VOCAB_SIZE, d_model=D_MODEL, max_position_embeddings=MAX_POSITION,
        type_vocab_size=TYPE_VOCAB_SIZE, norm_cls=HermitianLayerNorm, norm_eps=NORM_EPS,
    )
    model = HermitianBertModel(D_MODEL, NUM_HEADS, NUM_LAYERS, D_FF, norm_cls=HermitianLayerNorm, norm_eps=NORM_EPS)
    embeddings.load_state_dict(checkpoint["embeddings"])
    model.load_state_dict(checkpoint["model"])
    mask_token_id = tokenizer.mask_token_id
    for module in (embeddings, model):
        module.eval()
        for p in module.parameters():
            p.requires_grad_(False)
    layer0 = model.layers[0]
    word_emb_real = embeddings.word_embeddings_real.weight
    word_emb_imag = embeddings.word_embeddings_imag.weight

    mask_generator = torch.Generator().manual_seed(1337)
    print(f"Construction du jeu de validation commun (WikiText-2, offset={SEARCH_OFFSET}, N={N_VAL})...")
    val_cached, _ = build_cached_examples(embeddings, layer0, tokenizer, N_VAL, SEARCH_OFFSET, mask_generator)

    for label, path in CHECKPOINTS.items():
        if not os.path.exists(path):
            print(f"(absent, ignoré : {path})")
            continue
        evaluate_checkpoint(path, val_cached, embeddings, layer0, word_emb_real, word_emb_imag, mask_token_id)


if __name__ == "__main__":
    main()
