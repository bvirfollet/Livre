"""« Petite Enfance » (2026-10-09, contribution Gémini `Tokenisation_stellaire`) --
apprentissage NON SUPERVISÉ d'une table de phase lexicale θ(w)∈R^(vocab,D_MODEL)
structurée, destinée à remplacer la table ALÉATOIRE (`get_lexical_phase_table`,
`scripts/train_cross_attention_interface.py`) qui a déjà démontré un gain réel
(val acc statique 0.0533->0.1000, cf. docs/DevPlan.md).

PORTÉE: n'entraîne QUE θ(w) -- aucun paramètre de `layer0` (attention/FFN) ou
  des embeddings n'est touché, cohérent avec l'hypothèse de squelette gelé de
  toute cette session (Étage 1 seul du triptyque proposé par Gémini, pas les
  Étages 2/3 qui impliqueraient de dégeler layer0 -- changement de portée
  explicitement non engagé pour l'instant).
INVALIDE_SI: utilisé comme une garantie de convergence sémantique -- le critère
  d'arrêt est géométrique (anti-effondrement), pas une validation du contenu
  sémantique des orbites apprises.

Historique des corrections (2026-10-09, avant la version ci-dessous) :
  1. Dispersion = moyenne circulaire globale seule (|c1|^2->0, 1er moment
     circulaire) : ne détecte PAS un sous-ensemble du vocabulaire qui se
     regrouperait localement tout en laissant la moyenne globale équilibrée
     par un autre sous-groupe -- vérifié empiriquement (cos_sim des paires
     aléatoires continuait de monter malgré une dispersion globale plate).
  2. Correctif proposé par Gémini (minimiser E[cos(Δθ)] sur des paires
     aléatoires) : mathématiquement ÉQUIVALENT EN ESPÉRANCE à (1) --
     E[cos(Δθ)] sur des paires i.i.d. = |c1|^2 -- hérite du même angle
     mort, vérifié analytiquement : DEUX CLUSTERS ANTIPODAUX (0, π) donnent
     c1=0, EXACTEMENT comme une distribution uniforme -- indiscernables.
     Symétriquement, la perte initiale de Claude (cos²(Δθ), ≡ 2e moment
     circulaire c2) ne détecte pas deux clusters en QUADRATURE (0, π/2) --
     même valeur que l'uniforme. Chaque moment pris isolément a son propre
     angle mort ; seule la somme des DEUX (|c1|²+|c2|²) distingue les trois
     cas (vérifié numériquement : uniforme≈0, antipodal=1.0, quadrature=0.5,
     jamais confondus) -- retenu ci-dessous.
  3. Dispersion calculée sur l'ensemble du vocabulaire (30522 mots) : sur un
     petit corpus (500 lignes), seuls ~17% des mots apparaissent dans des
     paires de cooccurrence -- la moyenne sur les 83% de mots INERTES
     (jamais mis à jour, restés à leur phase aléatoire initiale) masque
     tout regroupement réel du sous-ensemble ACTIF. Corrigé : dispersion et
     diagnostic calculés UNIQUEMENT sur le sous-ensemble de mots qui
     apparaissent réellement dans au moins une paire de cooccurrence.

Mécanisme final :
  - Cohérence locale : cooccurrences proches (fenêtre glissante sur WikiText)
    poussées vers Δθ->0 (cos(θ_i-θ_j)->1), moyenné sur les D_MODEL canaux.
  - Dispersion (anti-anisotropie, moments 1 et 2 combinés) : calculée sur le
    sous-ensemble ACTIF du vocabulaire (mots apparus dans au moins une paire).
  - Diagnostic/garde-fou : similarité cosinus moyenne entre paires de mots
    ACTIFS tirées au hasard (pas les cooccurrences) -- doit rester proche de
    son niveau d'initialisation aléatoire (~1/sqrt(D_MODEL)), pas dériver
    vers le haut pendant l'entraînement.
"""
import math
import os
import sys

import torch
from transformers import BertTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_mlm_wikitext import load_wikitext_lines

D_MODEL = 128
VOCAB_SIZE = 30522  # bert-tiny (prajjwal1/bert-tiny)
WINDOW = 5  # fenêtre de cooccurrence (mots de part et d'autre)
N_LINES = 20000  # taille du corpus de scan pour extraire les cooccurrences
LAMBDA_DISP = 1.0  # poids du terme de dispersion face à la cohérence locale
LR = 0.001  # 2026-10-09 : calibré pour le régime mini-lots (~57 pas/epoch à N_LINES=20000/BATCH_SIZE=4096) -- 0.05 (calibré en pas complet) fait exploser la dispersion en 1-2 epochs sous mini-lots
N_EPOCHS = 60
BATCH_SIZE = 4096  # paires de cooccurrence par batch
PHASE_SEED = 20261009
DISPERSION_GUARD_COS = 0.15  # garde-fou de santé, pas un critère d'arrêt positif (cf. docstring)
N_RANDOM_PAIRS_DIAG = 2000


def extract_cooccurrence_pairs(tokenizer, n_lines, window, seed):
    """Scanne WikiText, tokenise chaque ligne, émet toutes les paires
    (mot_i, mot_j) à distance <= `window`, en excluant les tokens spéciaux
    ([CLS],[SEP],[PAD],[MASK],[UNK]) et les paires d'un mot avec lui-même."""
    special_ids = {tokenizer.cls_token_id, tokenizer.sep_token_id, tokenizer.pad_token_id,
                   tokenizer.mask_token_id, tokenizer.unk_token_id}
    lines = load_wikitext_lines(n_lines, offset=0)
    pairs_i, pairs_j = [], []
    for line in lines:
        ids = tokenizer(line, truncation=True, max_length=64)["input_ids"]
        ids = [t for t in ids if t not in special_ids]
        n = len(ids)
        for pos in range(n):
            for d in range(1, window + 1):
                if pos + d < n:
                    wi, wj = ids[pos], ids[pos + d]
                    if wi != wj:
                        pairs_i.append(wi)
                        pairs_j.append(wj)
    return torch.tensor(pairs_i, dtype=torch.long), torch.tensor(pairs_j, dtype=torch.long)


def coherence_loss(theta, idx_i, idx_j):
    """1 - cos(θ_i-θ_j) moyenné sur les canaux et les paires -- minimal
    quand les mots cooccurrents partagent la même phase par canal."""
    d = theta[idx_i] - theta[idx_j]
    return (1.0 - torch.cos(d)).mean()


def dispersion_loss(theta, sample_idx):
    """|c1|^2 + |c2|^2 (1er et 2e moments circulaires combinés) sur
    `sample_idx` -- cf. docstring module pour la justification de la
    combinaison (chaque moment seul a un angle mort géométrique distinct)."""
    z1 = torch.complex(torch.cos(theta[sample_idx]), torch.sin(theta[sample_idx]))
    z2 = torch.complex(torch.cos(2 * theta[sample_idx]), torch.sin(2 * theta[sample_idx]))
    c1 = z1.mean(dim=0)
    c2 = z2.mean(dim=0)
    return (c1.abs() ** 2).mean() + (c2.abs() ** 2).mean()


def measure_pair_similarity(theta, idx_pool, n_pairs, generator):
    """Similarité cosinus moyenne entre paires tirées au hasard DANS
    `idx_pool` (restreint au sous-ensemble actif, cf. docstring module)."""
    n = idx_pool.shape[0]
    a = idx_pool[torch.randint(0, n, (n_pairs,), generator=generator)]
    b = idx_pool[torch.randint(0, n, (n_pairs,), generator=generator)]
    keep = a != b
    a, b = a[keep], b[keep]
    with torch.no_grad():
        za = torch.complex(torch.cos(theta[a]), torch.sin(theta[a]))
        zb = torch.complex(torch.cos(theta[b]), torch.sin(theta[b]))
        cos_sim = (za.conj() * zb).mean(dim=-1).abs()
    return cos_sim.mean().item()


def train_lexical_phase_table(n_lines=N_LINES, n_epochs=N_EPOCHS, lr=LR, lambda_disp=LAMBDA_DISP,
                               batch_size=BATCH_SIZE, seed=PHASE_SEED, verbose=True):
    tokenizer = BertTokenizer.from_pretrained("prajjwal1/bert-tiny")
    if verbose:
        print(f"Extraction des cooccurrences (fenêtre={WINDOW}, {n_lines} lignes)...")
    pairs_i, pairs_j = extract_cooccurrence_pairs(tokenizer, n_lines, WINDOW, seed)
    n_pairs = pairs_i.shape[0]
    active_words = torch.unique(torch.cat([pairs_i, pairs_j]))
    if verbose:
        print(f"{n_pairs} paires de cooccurrence extraites, "
              f"{active_words.shape[0]} mots actifs sur {VOCAB_SIZE} "
              f"({100*active_words.shape[0]/VOCAB_SIZE:.1f}%).")

    gen = torch.Generator().manual_seed(seed)
    theta = torch.nn.Parameter(torch.rand(VOCAB_SIZE, D_MODEL, generator=gen) * 2 * math.pi)
    optimizer = torch.optim.Adam([theta], lr=lr)
    diag_generator = torch.Generator().manual_seed(seed + 1)
    perm_generator = torch.Generator().manual_seed(seed + 2)

    cos_sim_init = measure_pair_similarity(theta.detach(), active_words, N_RANDOM_PAIRS_DIAG, diag_generator)
    if verbose:
        print(f"cos_sim(mots actifs) avant entraînement (référence bruit) = {cos_sim_init:.4f}")

    prev_coh = None
    for epoch in range(n_epochs):
        perm = torch.randperm(n_pairs, generator=perm_generator)
        total_coh, total_disp, n_batches = 0.0, 0.0, 0
        for start in range(0, n_pairs, batch_size):
            batch_idx = perm[start:start + batch_size]
            idx_i, idx_j = pairs_i[batch_idx], pairs_j[batch_idx]

            l_coh = coherence_loss(theta, idx_i, idx_j)
            l_disp = dispersion_loss(theta, active_words)
            loss = l_coh + lambda_disp * l_disp

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_coh += l_coh.item()
            total_disp += l_disp.item()
            n_batches += 1

        avg_coh = total_coh / n_batches
        cos_sim_active = measure_pair_similarity(theta.detach(), active_words, N_RANDOM_PAIRS_DIAG, diag_generator)
        if verbose:
            print(f"epoch {epoch:3d}  L_coherence={avg_coh:.4f}  "
                  f"L_dispersion={total_disp/n_batches:.4f}  "
                  f"cos_sim(mots actifs)={cos_sim_active:.4f}  "
                  f"(garde-fou < {DISPERSION_GUARD_COS}, référence bruit={cos_sim_init:.4f})")
        if cos_sim_active >= DISPERSION_GUARD_COS:
            if verbose:
                print(f"⚠️ Garde-fou de dispersion dépassé à l'epoch {epoch} "
                      f"(cos_sim={cos_sim_active:.4f} >= {DISPERSION_GUARD_COS}) -- la cohérence locale "
                      f"écrase la dispersion, revoir lambda_disp.")
            break
        if prev_coh is not None and abs(avg_coh - prev_coh) < 1e-4:
            if verbose:
                print(f"L_coherence stabilisée à l'epoch {epoch} ({avg_coh:.4f}) -- arrêt.")
            break
        prev_coh = avg_coh

    return theta.detach()


if __name__ == "__main__":
    theta_final = train_lexical_phase_table()
    out_path = "docs/results/lexical_phase_table_structured.pt"
    torch.save(theta_final, out_path)
    print(f"\nTable de phase structurée sauvegardée : {out_path}")
