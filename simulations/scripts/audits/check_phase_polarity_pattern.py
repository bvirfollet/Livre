"""Vérification de falsifiabilité (2026-10-04) — la phase code-t-elle une
polarité/nuance sémantique dans l'architecture ACTUELLE, avant d'utiliser
toute métrique de cohérence hermitienne comme preuve de nuance ?

Origine : objection de Gémini (2026-10-04, cf. échange sur
`scripts/audits/diagnose_semantic_coherence.py`) illustrée par l'exemple
"justice (réel) / juste, injuste, arbitraire (phases)" -- Bertrand a
reconnu que cet exemple reflète son intuition de conception, pas un
mécanisme implémenté (`graph_laplacian_phase_word_init`, phase_scheme=
"independent", dérive la phase d'un mot de son graphe k-NN de similarité
RÉELLE, pas d'un axe de polarité construit ou appris).

Méthode : mesure `cos(Δθ)=Re(<w1|w2>)/(‖w1‖‖w2‖)` (même convention que
`bichannel_hermitian_logits`, `proj_re/amplitude`) sur trois familles de
paires de mots -- antonymes, synonymes, aléatoires -- toutes tokenisées
en un seul token WordPiece (pas de sous-mots, pas de [UNK]). Si la phase
encodait réellement une polarité, les antonymes devraient se distinguer
nettement des synonymes/aléatoires sur cette mesure. Si les trois
familles sont indiscernables, la phase ne porte actuellement AUCUN
signal de polarité -- confirme qu'interpréter un écart de cohérence
hermitienne comme "accord de nuance" serait une affirmation non fondée.

PORTÉE: diagnostic passif, aucun gradient. Paires choisies manuellement
  (anglais courant, candidates probables pour un tokenizer WordPiece non
  casé) -- filtrées automatiquement pour ne garder que celles qui
  tokenisent en un seul token.
INVALIDE_SI: un résultat "pas de distinction" ici ne prouve PAS que la
  phase est inutile en général -- seulement qu'elle ne code pas (encore)
  de polarité DANS CETTE CONSTRUCTION PRÉCISE (dérivée d'un graphe de
  proximité réelle, jamais entraînée à distinguer des antonymes).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from transformers import BertTokenizer

from run_order_effect_validation import D_MODEL, MAX_POSITION, NORM_EPS, TYPE_VOCAB_SIZE, VOCAB_SIZE
from src.hermitian.embeddings import HermitianEmbeddings
from src.hermitian.norm import HermitianLayerNorm
from train_cross_attention_interface import HERMITIAN_MLM_CHECKPOINT

ANTONYM_PAIRS = [
    ("good", "bad"), ("hot", "cold"), ("big", "small"), ("true", "false"),
    ("high", "low"), ("strong", "weak"), ("happy", "sad"), ("love", "hate"),
    ("light", "dark"), ("fast", "slow"), ("young", "old"), ("rich", "poor"),
    ("easy", "hard"), ("open", "closed"), ("full", "empty"), ("win", "lose"),
]

SYNONYM_PAIRS = [
    ("good", "great"), ("hot", "warm"), ("big", "large"), ("true", "correct"),
    ("high", "tall"), ("strong", "powerful"), ("happy", "glad"), ("love", "adore"),
    ("fast", "quick"), ("young", "youthful"), ("rich", "wealthy"), ("easy", "simple"),
]


def single_token_id(tokenizer, word):
    ids = tokenizer.encode(word, add_special_tokens=False)
    if len(ids) != 1:
        return None
    if ids[0] == tokenizer.unk_token_id:
        return None
    return ids[0]


def cos_phase(emb_real, emb_imag, i, j):
    w1_r, w1_i = emb_real[i], emb_imag[i]
    w2_r, w2_i = emb_real[j], emb_imag[j]
    proj_re = (w1_r * w2_r).sum() + (w1_i * w2_i).sum()
    norm1 = torch.sqrt((w1_r**2 + w1_i**2).sum())
    norm2 = torch.sqrt((w2_r**2 + w2_i**2).sum())
    return (proj_re / (norm1 * norm2 + 1e-8)).item()


def real_cos(emb_real, i, j):
    v1 = emb_real[i] / emb_real[i].norm().clamp(min=1e-8)
    v2 = emb_real[j] / emb_real[j].norm().clamp(min=1e-8)
    return (v1 @ v2).item()


def main():
    checkpoint = torch.load(HERMITIAN_MLM_CHECKPOINT, map_location="cpu")
    tokenizer = BertTokenizer.from_pretrained("prajjwal1/bert-tiny")
    embeddings = HermitianEmbeddings(
        vocab_size=VOCAB_SIZE, d_model=D_MODEL, max_position_embeddings=MAX_POSITION,
        type_vocab_size=TYPE_VOCAB_SIZE, norm_cls=HermitianLayerNorm, norm_eps=NORM_EPS,
    )
    embeddings.load_state_dict(checkpoint["embeddings"])
    emb_real = embeddings.word_embeddings_real.weight.detach()
    emb_imag = embeddings.word_embeddings_imag.weight.detach()
    vocab_size = emb_real.shape[0]

    def process(pairs, label):
        rows = []
        for w1, w2 in pairs:
            id1, id2 = single_token_id(tokenizer, w1), single_token_id(tokenizer, w2)
            if id1 is None or id2 is None:
                print(f"  (ignoré, sous-mot ou [UNK] : {w1}/{w2})")
                continue
            rows.append((w1, w2, real_cos(emb_real, id1, id2), cos_phase(emb_real, emb_imag, id1, id2)))
        if not rows:
            return None
        real_vals = torch.tensor([r[2] for r in rows])
        phase_vals = torch.tensor([r[3] for r in rows])
        print(f"\n=== {label} (n={len(rows)}) ===")
        for w1, w2, rc, cp in rows:
            print(f"  {w1:>10} / {w2:<10}  cos_reel={rc:+.4f}  cos_phase_hermitien={cp:+.4f}")
        print(f"  Moyenne cos_reel={real_vals.mean():.4f}  Moyenne cos_phase_hermitien={phase_vals.mean():.4f}  std={phase_vals.std():.4f}")
        return real_vals, phase_vals

    torch.manual_seed(13)
    random_pairs_ids = [(torch.randint(0, vocab_size, (1,)).item(), torch.randint(0, vocab_size, (1,)).item()) for _ in range(16)]
    random_real = torch.tensor([real_cos(emb_real, i, j) for i, j in random_pairs_ids])
    random_phase = torch.tensor([cos_phase(emb_real, emb_imag, i, j) for i, j in random_pairs_ids])
    print(f"=== Témoin aléatoire (n={len(random_pairs_ids)}) ===")
    print(f"  Moyenne cos_reel={random_real.mean():.4f}  Moyenne cos_phase_hermitien={random_phase.mean():.4f}  std={random_phase.std():.4f}")

    process(ANTONYM_PAIRS, "Antonymes")
    process(SYNONYM_PAIRS, "Synonymes")


if __name__ == "__main__":
    main()
