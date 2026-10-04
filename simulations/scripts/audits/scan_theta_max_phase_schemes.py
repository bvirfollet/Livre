"""Audit passif (2026-10-03) — comparaison du schéma de phase multiplicatif
actuel (`graph_laplacian_phase_word_init`, `z=w_BERT·e^{iθ}`) contre le
schéma additif proposé par Gémini (`z_real=w_BERT` intact,
`z_imag=‖w_BERT‖·sin(θ)`), à plusieurs valeurs de `theta_max`.

Contexte : `theta_max=π/10` (18°) est la valeur active dans
`train_mlm_wikitext.py` (le script qui produit le squelette gelé utilisé
dans tout le fil d'entraînement de l'interface encodeur/décodeur,
cf. `docs/DevPlan.md`). Elle avait été fixée le 2026-09-25 après qu'une
version non bridée (`θ=π·tanh(...)`) ait corrompu ~19% du canal réel
(cos(θ) s'effondrant ou changeant de signe). Discussion du 2026-10-03
(Bertrand/Claude/Gémini) : le ratio imaginaire/réel mesuré sur le
squelette actuel n'est que de ~6% — probablement insuffisant pour tout
test reposant sur une vraie substance de phase (ex. scan d'angles de
type aspect astrologique, cf. section correspondante de `docs/DevPlan.md`).

Résultat (voir `docs/DevPlan.md`, section du 2026-10-03, pour le tableau
complet) : à `theta_max` égal, les deux schémas donnent sensiblement le
même ratio imag/réel, mais le schéma multiplicatif corrompt le canal réel
de façon croissante (3,7% à 60°, effondrement numérique total à 90°)
alors que le schéma additif reste à 0% de corruption à tout `theta_max`
testé, au prix d'une inflation modeste de la norme totale (+4,9% au pire
cas mesuré, 90°). Conclusion : le schéma additif permet de pousser
`theta_max` bien au-delà de ce qui était jugé possible, sans le compromis
de corruption qui limitait le schéma actuel.

PORTÉE: diagnostic passif pur — construit des embeddings, ne modifie rien
  dans `src/`, ne lance aucun entraînement.
INVALIDE_SI: utilisé pour conclure que le schéma additif résout tout —
  limite partagée par les DEUX schémas, non résolue ici : `z_imag` reste
  dans les deux cas PARALLÈLE à `w_BERT` (même direction, mise à l'échelle
  par `sin(θ)` uniquement), pas une direction complexe réellement
  indépendante. Donner à `z_imag` une direction propre (pas colinéaire au
  réel) reste un chantier séparé, non engagé par ce scan.
"""
import math
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from transformers import BertTokenizer, BertModel
from run_order_effect_validation import D_MODEL, MAX_POSITION, TYPE_VOCAB_SIZE, VOCAB_SIZE
from src.hermitian.embeddings import HermitianEmbeddings, graph_laplacian_phase_word_init
from src.hermitian.norm import HermitianLayerNorm

THETA_MAX_GRID_DEG = [18, 30, 45, 60, 90]  # 18deg = pi/10, valeur actuellement active en production


def build_multiplicative(teacher, word_reserved_mask, theta_max):
    emb = HermitianEmbeddings(vocab_size=VOCAB_SIZE, d_model=D_MODEL, max_position_embeddings=MAX_POSITION,
                               type_vocab_size=TYPE_VOCAB_SIZE, norm_cls=HermitianLayerNorm, norm_eps=1e-8)
    with torch.no_grad():
        emb.word_embeddings_real.weight.copy_(teacher.embeddings.word_embeddings.weight)
    graph_laplacian_phase_word_init(emb.word_embeddings_real, emb.word_embeddings_imag,
                                     reserved_token_mask=word_reserved_mask, theta_max=theta_max)
    return emb


def compute_fiedler(w_bert, reserved_mask, k_neighbors=15):
    """Reproduit exactement la construction du graphe k-NN + valeur propre
    de Fiedler de `graph_laplacian_phase_word_init` (cf. `src/hermitian/
    embeddings.py`), pour pouvoir appliquer le même signal de phase à la
    construction additive."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla

    vocab_size = w_bert.shape[0]
    w_norm = torch.nn.functional.normalize(w_bert, dim=1)
    chunk = 2000
    topk_idx = torch.zeros(vocab_size, k_neighbors, dtype=torch.long)
    topk_val = torch.zeros(vocab_size, k_neighbors)
    for start in range(0, vocab_size, chunk):
        end = min(start + chunk, vocab_size)
        sims = w_norm[start:end] @ w_norm.T
        sims[torch.arange(end - start), torch.arange(start, end)] = -2.0
        sims[:, reserved_mask] = -2.0
        vals, idx = torch.topk(sims, k_neighbors, dim=1)
        topk_idx[start:end] = idx
        topk_val[start:end] = vals
    rows = torch.arange(vocab_size).unsqueeze(1).expand(-1, k_neighbors).reshape(-1).numpy()
    cols = topk_idx.reshape(-1).numpy()
    vals_np = topk_val.clamp_min(0).reshape(-1).detach().numpy()
    adjacency = sp.coo_matrix((vals_np, (rows, cols)), shape=(vocab_size, vocab_size)).tocsr()
    adjacency = adjacency.maximum(adjacency.T)
    keep_mask = sp.diags((~reserved_mask).numpy().astype(vals_np.dtype))
    adjacency = keep_mask @ adjacency @ keep_mask
    adjacency.eliminate_zeros()
    degree = torch.from_numpy(adjacency.sum(axis=1)).flatten().to(torch.float32)
    d_inv_sqrt = sp.diags((1.0 / degree.clamp_min(1.0).sqrt()).numpy())
    normalized_adjacency = d_inv_sqrt @ adjacency @ d_inv_sqrt
    _, eigenvectors = spla.eigsh(normalized_adjacency, k=2, which="LM")
    return torch.from_numpy(eigenvectors[:, 0].copy()).to(torch.float32)


def main():
    tokenizer = BertTokenizer.from_pretrained("prajjwal1/bert-tiny")
    teacher = BertModel.from_pretrained("prajjwal1/bert-tiny")
    all_tokens = tokenizer.convert_ids_to_tokens(list(range(VOCAB_SIZE)))
    word_reserved_mask = torch.tensor(["unused" in t for t in all_tokens])

    print("=== Schéma MULTIPLICATIF actuel (z=w_BERT·e^{iθ}) ===")
    for theta_max_deg in THETA_MAX_GRID_DEG:
        theta_max = math.radians(theta_max_deg)
        emb = build_multiplicative(teacher, word_reserved_mask, theta_max)
        w_re = emb.word_embeddings_real.weight[~word_reserved_mask]
        w_im = emb.word_embeddings_imag.weight[~word_reserved_mask]
        norms = torch.sqrt(w_re.norm(dim=-1) ** 2 + w_im.norm(dim=-1) ** 2)
        ratio_im_re = w_im.norm(dim=-1) / w_re.norm(dim=-1).clamp(min=1e-8)
        # "corruption" : fraction du vocabulaire ou cos(theta) < 0.9 (perte de >10% d'alignement reel)
        cos_theta_proxy = w_re.norm(dim=-1) / norms.clamp(min=1e-8)
        corruption_frac = (cos_theta_proxy < 0.9).float().mean().item()
        print(f"theta_max={theta_max_deg:3d}deg : ratio imag/reel moyen={ratio_im_re.mean():.4f}  "
              f"corruption (cos<0.9)={corruption_frac:.4f}  norme std/moyenne={(norms.std() / norms.mean()).item():.4f}")

    print("\n=== Schéma ADDITIF proposé par Gémini (z_real=w_BERT intact, z_imag=‖w_BERT‖·sin(θ)) ===")
    w_bert = teacher.embeddings.word_embeddings.weight
    fiedler = compute_fiedler(w_bert, word_reserved_mask)

    for theta_max_deg in THETA_MAX_GRID_DEG:
        theta_max = math.radians(theta_max_deg)
        theta = theta_max * torch.tanh(fiedler / fiedler.std())
        theta = torch.where(word_reserved_mask, torch.zeros_like(theta), theta)
        w_norms = w_bert.norm(dim=-1)
        z_real = w_bert  # intact a 100%, aucune corruption possible par construction
        z_imag = w_norms.unsqueeze(1) * torch.sin(theta).unsqueeze(1) * (w_bert / w_norms.unsqueeze(1).clamp(min=1e-8))
        w_re = z_real[~word_reserved_mask]
        w_im = z_imag[~word_reserved_mask]
        norms = torch.sqrt(w_re.norm(dim=-1) ** 2 + w_im.norm(dim=-1) ** 2)
        ratio_im_re = w_im.norm(dim=-1) / w_re.norm(dim=-1).clamp(min=1e-8)
        norm_inflation = norms / w_re.norm(dim=-1).clamp(min=1e-8)
        print(f"theta_max={theta_max_deg:3d}deg : ratio imag/reel moyen={ratio_im_re.mean():.4f}  "
              f"corruption reelle=0.0000 (intact par construction)  "
              f"inflation de norme moyenne={norm_inflation.mean():.4f}  std/moyenne={(norms.std() / norms.mean()).item():.4f}")


if __name__ == "__main__":
    main()
