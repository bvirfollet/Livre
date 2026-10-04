"""Grammaire vs concept — où se concentrent les erreurs de v22c ? (2026-10-04)

Origine : discussion Bertrand/Gémini sur la distinction mots-fonction
(classe fermée -- déterminants, pronoms, prépositions, auxiliaires) vs
mots de contenu (classe ouverte -- noms, verbes, adjectifs, adverbes).
Hypothèse de Bertrand : la grammaire nécessite un effondrement net (un
"je" mal placé est un échec, pas une variante acceptable), le lexique de
contenu tolère/bénéficie de rester en mode superposé. Avant de construire
un mécanisme de collapse différencié (Attention+FFN), vérifier d'abord si
v22c échoue déjà différemment sur les deux catégories.

Méthode : liste de mots-fonction anglais courants (déterminants, pronoms,
prépositions, conjonctions, auxiliaires/modaux, négation) -- liste fermée
et standard (pas une invention ad hoc, cf. linguistique descriptive de
l'anglais, classe fermée). Pour chaque exemple de validation, le mot
cible est classé "grammaire" s'il figure dans cette liste, "concept"
sinon. Top-1 littéral (Born brut) et Top-1 sémantique (k=20, même
protocole que `diagnose_semantic_topk.py`) calculés séparément par
catégorie.

PORTÉE: v22c uniquement par défaut (checkpoint de référence) -- CHECKPOINTS
  étendu si comparaison utile.
INVALIDE_SI: le decoupage WordPiece scinde le mot cible en sous-mots --
  `tokenizer.convert_ids_to_tokens` sur un seul id renvoie toujours un
  "mot" WordPiece unique (potentiellement un fragment "##xyz"), classé
  tel quel -- les fragments de sous-mots ne sont jamais dans la liste
  fermée de mots-fonction, donc comptés "concept" par défaut (effet de
  bord mineur, pas corrigé ici).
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
    build_cached_examples, superposed_mode_projection,
)

K_NEIGHBORS = 20

CHECKPOINTS = {
    "v22c (harmonique + VICReg, référence)": "docs/results/trained_cross_attention_v22c_harmonic_vicreg_best.pt",
}

FUNCTION_WORDS = set("""
the a an this that these those my your his her its our their
i you he she it we they me him us them mine yours his hers ours theirs
who whom which what whose
in on at by for with about against between into through during before
after above below to from up down of off over under
and but or nor so yet although because since unless while
is am are was were be been being have has had do does did
will would shall should may might must can could
not no nor
""".split())


def classify(word):
    w = word.lower().lstrip("#")
    return "grammaire" if w in FUNCTION_WORDS else "concept"


def evaluate_checkpoint(path, val_cached, word_emb_real, word_emb_imag, mask_token_id, emb_real_norm, thresholds, tokenizer):
    ckpt = torch.load(path, map_location="cpu")
    cross_attn = HermitianCrossAttention(D_MODEL, NUM_HEADS, dropout=DROPOUT)
    cross_attn.load_state_dict(ckpt["cross_attn"])
    cross_attn.eval()
    interface_norm = HermitianLayerNorm(D_MODEL, eps=NORM_EPS)
    interface_norm.load_state_dict(ckpt["interface_norm"])
    interface_norm.eval()

    stats = {"grammaire": {"n": 0, "literal": 0, "semantic": 0}, "concept": {"n": 0, "literal": 0, "semantic": 0}}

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
            out_real, out_imag = cross_attn(query_real, query_imag, mem_real, mem_imag)
            norm_real, norm_imag = interface_norm(out_real[:, 0, :], out_imag[:, 0, :])
            proj_re = norm_real @ word_emb_real.T + norm_imag @ word_emb_imag.T
            proj_im = norm_real @ word_emb_imag.T - norm_imag @ word_emb_real.T
            amp_sq = proj_re ** 2 + proj_im ** 2
            amp_sq[0, mask_token_id] = -1.0

        label = ex["label_id"]
        word = tokenizer.convert_ids_to_tokens([label])[0]
        cat = classify(word)
        pred = amp_sq[0].argmax().item()

        stats[cat]["n"] += 1
        stats[cat]["literal"] += int(pred == label)
        sim_pred_target = (emb_real_norm[pred] @ emb_real_norm[label]).item()
        stats[cat]["semantic"] += int(sim_pred_target >= thresholds[label])

    print(f"\n=== {path} ===")
    for cat in ("grammaire", "concept"):
        n = stats[cat]["n"]
        if n == 0:
            print(f"  {cat:>10} : (aucun exemple)")
            continue
        print(f"  {cat:>10} (n={n:>3}) : Top-1 littéral={stats[cat]['literal']/n:.4f}  "
              f"Top-1 sémantique(k={K_NEIGHBORS})={stats[cat]['semantic']/n:.4f}")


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

    emb_real_norm = word_emb_real.detach() / word_emb_real.detach().norm(dim=-1, keepdim=True).clamp(min=1e-8)
    unique_labels = sorted(set(ex["label_id"] for ex in val_cached))
    thresholds = {}
    for label in unique_labels:
        sims = emb_real_norm @ emb_real_norm[label]
        sorted_sims, _ = torch.sort(sims, descending=True)
        thresholds[label] = sorted_sims[K_NEIGHBORS].item()

    # Répartition globale grammaire/concept du jeu de validation (diagnostic)
    counts = {"grammaire": 0, "concept": 0}
    for ex in val_cached:
        word = tokenizer.convert_ids_to_tokens([ex["label_id"]])[0]
        counts[classify(word)] += 1
    print(f"\nRépartition du jeu de validation : grammaire={counts['grammaire']}  concept={counts['concept']}")

    for cp_label, path in CHECKPOINTS.items():
        if not os.path.exists(path):
            print(f"(absent, ignoré : {path})")
            continue
        evaluate_checkpoint(path, val_cached, word_emb_real, word_emb_imag, mask_token_id, emb_real_norm, thresholds, tokenizer)


if __name__ == "__main__":
    main()
