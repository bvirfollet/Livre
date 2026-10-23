"""« Petite Enfance », version CURRICULUM (2026-10-09) -- reprend
`scripts/train_lexical_phase_table.py` (table θ(w) apprise, dispersion
circulaire combinée |c1|²+|c2|², cf. ce fichier pour l'historique complet
des corrections) en ajoutant un ORDRE D'EXPOSITION progressif plutôt
qu'un mélange aléatoire de toutes les paires dès le départ.

Origine (Bertrand, 2026-10-09) : une perte purement attractive (cohérence
locale sur cooccurrences) a son minimum global à l'effondrement total
(tous les mots à la même phase) -- la dispersion (VICReg circulaire)
empêche ce minimum dégénéré, mais ne dit rien sur VERS LEQUEL des
optima non-dégénérés la descente de gradient converge en pratique.
Analogie développementale : un enfant apprend d'abord les sons fréquents
et structurants (répétition) avant les nuances rares -- la hiérarchie
étoile/planète émerge de l'ORDRE d'exposition, pas d'un codebook imposé
a priori (ce qui répond à l'objection de Bertrand sur la base de
référence pour l'assignation étoile/planète, et évite le risque
d'effondrement de codebook d'une assignation apprise par gradient,
cf. docs/DevPlan.md).

Mécanisme :
  - Rang de fréquence de chaque mot (comptage sur le corpus scanné).
  - Curriculum en `N_STAGES` paliers, le palier `s` n'autorise que les
    paires dont LES DEUX mots sont dans les `frontier(s)` mots les plus
    fréquents -- `frontier` croît géométriquement du palier 0 (le noyau
    dur, mots très fréquents) au dernier (vocabulaire actif complet).
  - Dispersion calculée sur le sous-ensemble ACTIF-JUSQU'ICI (le
    `frontier` courant), pas sur le vocabulaire final entier -- cohérent
    avec la correction (3) déjà validée dans la version non-curriculum
    (dispersion diluée par des mots encore inertes).

Correctif (2026-10-09, Bertrand) : la fréquence BRUTE est une MAUVAISE
  proxy de centralité sémantique -- vérifié directement, les 50 mots les
  plus fréquents de WikiText sont quasi exclusivement des mots-outils et
  de la ponctuation (`the`, `,`, `.`, `of`, `in`, `and`, `a`, `to`...),
  pas des concepts (loi de Zipf : la fréquence brute privilégie
  mécaniquement la charpente grammaticale). Un curriculum basé dessus
  ferait des articles les premières "étoiles" -- l'inverse de
  l'intention. Corrigé : les mots-outils (liste anglaise standard
  ci-dessous), la ponctuation/les nombres, et les fragments WordPiece de
  continuation (`##...`, pas des mots entiers) sont EXCLUS du rang de
  fréquence avant la construction du curriculum -- seuls les mots de
  CONTENU (noms, verbes, adjectifs) peuvent devenir des "étoiles"
  précoces.

PORTÉE: même limite que la version non-curriculum -- n'entraîne QUE
  θ(w), `layer0` reste gelé.
"""
import math
import sys

import torch

sys.path.insert(0, "scripts")
from train_lexical_phase_table import (
    D_MODEL, VOCAB_SIZE, WINDOW, N_LINES, PHASE_SEED,
    extract_cooccurrence_pairs, coherence_loss, dispersion_loss, measure_pair_similarity,
)
from transformers import BertTokenizer

ENGLISH_STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are", "aren't",
    "as", "at", "be", "because", "been", "before", "being", "below", "between", "both", "but", "by",
    "can", "cannot", "could", "couldn't", "did", "didn't", "do", "does", "doesn't", "doing", "don't",
    "down", "during", "each", "few", "for", "from", "further", "had", "hadn't", "has", "hasn't", "have",
    "haven't", "having", "he", "he'd", "he'll", "he's", "her", "here", "here's", "hers", "herself",
    "him", "himself", "his", "how", "how's", "i", "i'd", "i'll", "i'm", "i've", "if", "in", "into",
    "is", "isn't", "it", "it's", "its", "itself", "let's", "me", "more", "most", "mustn't", "my",
    "myself", "no", "nor", "not", "of", "off", "on", "once", "only", "or", "other", "ought", "our",
    "ours", "ourselves", "out", "over", "own", "same", "shan't", "she", "she'd", "she'll", "she's",
    "should", "shouldn't", "so", "some", "such", "than", "that", "that's", "the", "their", "theirs",
    "them", "themselves", "then", "there", "there's", "these", "they", "they'd", "they'll", "they're",
    "they've", "this", "those", "through", "to", "too", "under", "until", "up", "very", "was", "wasn't",
    "we", "we'd", "we'll", "we're", "we've", "were", "weren't", "what", "what's", "when", "when's",
    "where", "where's", "which", "while", "who", "who's", "whom", "why", "why's", "with", "won't",
    "would", "wouldn't", "you", "you'd", "you'll", "you're", "you've", "your", "yours", "yourself",
    "yourselves", "also", "s", "t", "re", "ve", "ll", "d", "m",
}


def is_content_word(token):
    """Exclut mots-outils (liste ci-dessus), ponctuation/symboles, nombres
    purs, et fragments WordPiece de continuation (`##...`, pas des mots
    entiers) -- cf. docstring module, correctif Bertrand 2026-10-09."""
    if token.startswith("##"):
        return False
    if token.lower() in ENGLISH_STOPWORDS:
        return False
    if not any(c.isalpha() for c in token):  # ponctuation/nombres purs
        return False
    return True


N_STAGES = 8
MIN_FRONTIER = 300  # noyau dur initial : les MIN_FRONTIER mots les plus frequents
LR = 0.001
BATCH_SIZE = 4096
# 2026-10-09 (correctif) : un nombre d'EPOCHS fixe par palier est trompeur --
# les paliers precoces du curriculum ont beaucoup moins de paires (donc
# beaucoup moins de pas de gradient par epoch) que le palier final. Verifie
# empiriquement : meme SANS dispersion, L_coherence bouge a peine sur le
# palier 0 (100 mots, ~26 lots/epoch) en 10 epochs, pas un probleme de
# calibration de la dispersion. Fixe plutot un budget de PAS DE GRADIENT
# par palier, le nombre d'epochs necessaire en decoule.
TARGET_STEPS_PER_STAGE = 2000
# 2026-10-09 (correctif) : apres filtrage des mots-outils, les paliers
# precoces (mots de contenu, bien moins connectes entre eux) ont BEAUCOUP
# moins de paires -- parfois 1 seul lot/epoch. MAX_EPOCHS_PER_STAGE=60
# plafonnait alors le nombre REEL de pas de gradient tres en-dessous du
# budget vise (60 pas au lieu de 500-2000), expliquant une non-convergence
# qui n'etait pas un probleme de calibration de la dispersion mais un
# plafond d'epochs trop bas. Releve largement.
MAX_EPOCHS_PER_STAGE = 1000
# 2026-10-09 (correctif, 2e version) : lambda_disp = ratio*N_actif
# (LAMBDA_DISP_RATIO=2.03, calibre sur N=24681) s'est aussi avere FAUX --
# verifie empiriquement a N=300 (palier 0 reel) : la formule predit
# lambda=609, mais la VRAIE bonne valeur est lambda~1-2 (un facteur
# ~300-600x d'erreur). La relation lambda(N) n'est PAS proportionnelle a
# N comme suppose -- pas de formule fixe trouvee qui transfere entre
# echelles. Remplace par une AUTO-CALIBRATION par palier : court essai
# (quelques dizaines de pas, sur une COPIE de theta, sans affecter
# l'entrainement reel) avec plusieurs lambda candidats, retient celui qui
# fait le plus progresser L_coherence tout en gardant cos_sim sous un
# seuil de securite (marge sous DISPERSION_GUARD_COS).
# Grille large (3 ordres de grandeur), testee telle quelle a CHAQUE
# palier par calibrate_lambda_disp() -- pas de pre-mise a l'echelle par N,
# l'auto-calibration trouve la bonne valeur quel que soit N.
LAMBDA_CANDIDATES_BASE = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0, 100000.0]
CALIBRATION_STEPS = 30
CALIBRATION_SAFETY_MARGIN = 0.12  # cos_sim doit rester sous ce seuil pendant la calibration (marge sous 0.15)
DISPERSION_GUARD_COS = 0.15


def compute_word_frequency_rank(pairs_i, pairs_j, vocab_size, tokenizer=None):
    """Rang de fréquence par mot (0=le plus fréquent) à partir des
    occurrences dans les paires de cooccurrence déjà extraites.

    Si `tokenizer` est fourni (2026-10-09, correctif Bertrand) : les
    mots-outils/ponctuation/nombres/fragments WordPiece (cf.
    `is_content_word`) sont relégués APRÈS tous les mots de contenu,
    quelle que soit leur fréquence brute -- empêche les articles et la
    ponctuation de devenir les premières "étoiles" du curriculum (vérifié
    empiriquement : sans ce filtre, les 50 mots les plus fréquents de
    WikiText sont presque tous des mots-outils, loi de Zipf)."""
    counts = torch.zeros(vocab_size, dtype=torch.long)
    counts.scatter_add_(0, pairs_i, torch.ones_like(pairs_i))
    counts.scatter_add_(0, pairs_j, torch.ones_like(pairs_j))

    if tokenizer is not None:
        all_tokens = tokenizer.convert_ids_to_tokens(list(range(vocab_size)))
        is_content = torch.tensor([is_content_word(t) for t in all_tokens])
        # tri lexicographique : (non-contenu avant contenu=False trié en dernier, puis frequence desc)
        # -> cle de tri = (-is_content, -count) ; is_content=True (1) doit venir EN PREMIER (cle plus petite)
        sort_key = (-is_content.long()) * (counts.max().item() + 1) + (-counts)
        order = torch.argsort(sort_key)
    else:
        order = torch.argsort(counts, descending=True)

    rank = torch.empty(vocab_size, dtype=torch.long)
    rank[order] = torch.arange(vocab_size)
    return rank, counts


def geometric_frontier_schedule(n_stages, min_frontier, max_frontier):
    """Paliers de taille de vocabulaire actif, croissance géométrique de
    `min_frontier` à `max_frontier` sur `n_stages` paliers."""
    if n_stages == 1:
        return [max_frontier]
    ratio = (max_frontier / min_frontier) ** (1.0 / (n_stages - 1))
    return [int(min_frontier * ratio ** s) for s in range(n_stages)]


def calibrate_lambda_disp(theta, stage_pairs_i, stage_pairs_j, stage_active_words, lr, batch_size,
                           candidates, n_calib_steps, safety_margin, diag_generator, verbose=False):
    """Essai court (sur une COPIE de theta/optimizer, sans toucher à
    l'état réel) pour chaque `lambda` candidat -- retient celui qui fait
    le plus baisser `L_coherence` tout en gardant `cos_sim` sous
    `safety_margin` à la fin de l'essai. Cf. docstring module pour la
    raison (aucune formule lambda(N) trouvée ne transfère entre échelles)."""
    n_pairs = stage_pairs_i.shape[0]
    best_lambda, best_coh = candidates[0], float("inf")
    results = []
    for lam in candidates:
        theta_copy = torch.nn.Parameter(theta.detach().clone())
        opt = torch.optim.Adam([theta_copy], lr=lr)
        perm = torch.randperm(n_pairs)[:min(n_pairs, n_calib_steps * batch_size)]
        total_coh, n_batches = 0.0, 0
        for start in range(0, perm.shape[0], batch_size):
            idx = perm[start:start + batch_size]
            l_coh = coherence_loss(theta_copy, stage_pairs_i[idx], stage_pairs_j[idx])
            l_disp = dispersion_loss(theta_copy, stage_active_words)
            loss = l_coh + lam * l_disp
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_coh += l_coh.item()
            n_batches += 1
        cos_sim_final = measure_pair_similarity(theta_copy.detach(), stage_active_words, 1000, diag_generator)
        avg_coh = total_coh / max(1, n_batches)
        results.append((lam, avg_coh, cos_sim_final))
        if cos_sim_final < safety_margin and avg_coh < best_coh:
            best_coh, best_lambda = avg_coh, lam
    if verbose:
        print(f"    calibration lambda_disp : {[(l, round(c,4), round(s,4)) for l,c,s in results]} -> retenu={best_lambda}")
    return best_lambda


def train_lexical_phase_table_curriculum(n_lines=N_LINES, n_stages=N_STAGES,
                                          target_steps_per_stage=TARGET_STEPS_PER_STAGE,
                                          max_epochs_per_stage=MAX_EPOCHS_PER_STAGE,
                                          min_frontier=MIN_FRONTIER, lr=LR,
                                          lambda_candidates_base=LAMBDA_CANDIDATES_BASE,
                                          calibration_steps=CALIBRATION_STEPS,
                                          calibration_safety_margin=CALIBRATION_SAFETY_MARGIN,
                                          batch_size=BATCH_SIZE, seed=PHASE_SEED, verbose=True):
    tokenizer = BertTokenizer.from_pretrained("prajjwal1/bert-tiny")
    if verbose:
        print(f"Extraction des cooccurrences (fenêtre={WINDOW}, {n_lines} lignes)...")
    pairs_i, pairs_j = extract_cooccurrence_pairs(tokenizer, n_lines, WINDOW, seed)
    rank, counts = compute_word_frequency_rank(pairs_i, pairs_j, VOCAB_SIZE, tokenizer=tokenizer)
    active_words_final = torch.unique(torch.cat([pairs_i, pairs_j]))
    max_frontier = active_words_final.shape[0]
    if verbose:
        print(f"{pairs_i.shape[0]} paires, {max_frontier} mots actifs au total "
              f"({100*max_frontier/VOCAB_SIZE:.1f}% du vocabulaire).")

    frontiers = geometric_frontier_schedule(n_stages, min_frontier, max_frontier)
    if verbose:
        print(f"Paliers de curriculum (taille du vocabulaire actif) : {frontiers}")

    gen = torch.Generator().manual_seed(seed)
    theta = torch.nn.Parameter(torch.rand(VOCAB_SIZE, D_MODEL, generator=gen) * 2 * math.pi)
    optimizer = torch.optim.Adam([theta], lr=lr)
    diag_generator = torch.Generator().manual_seed(seed + 1)
    perm_generator = torch.Generator().manual_seed(seed + 2)

    rank_i, rank_j = rank[pairs_i], rank[pairs_j]
    pair_frontier = torch.maximum(rank_i, rank_j)  # une paire n'est "disponible" qu'une fois ses DEUX mots connus

    stopped = False
    for stage, frontier in enumerate(frontiers):
        stage_active_words = (rank < frontier).nonzero(as_tuple=True)[0]
        stage_pair_mask = pair_frontier < frontier
        stage_pairs_i, stage_pairs_j = pairs_i[stage_pair_mask], pairs_j[stage_pair_mask]
        n_stage_pairs = stage_pairs_i.shape[0]
        if verbose:
            print(f"\n--- Palier {stage} : frontier={frontier} mots, {n_stage_pairs} paires disponibles ---")
        if n_stage_pairs == 0:
            continue

        n_batches_per_epoch = max(1, math.ceil(n_stage_pairs / batch_size))
        epochs_for_stage = min(max_epochs_per_stage, max(1, math.ceil(target_steps_per_stage / n_batches_per_epoch)))
        lambda_disp = calibrate_lambda_disp(theta, stage_pairs_i, stage_pairs_j, stage_active_words, lr, batch_size,
                                             lambda_candidates_base, calibration_steps, calibration_safety_margin,
                                             diag_generator, verbose=verbose)
        if verbose:
            print(f"    ({n_batches_per_epoch} lots/epoch, {epochs_for_stage} epochs pour ~{target_steps_per_stage} pas, "
                  f"lambda_disp={lambda_disp:.1f})")

        cos_sim_init = measure_pair_similarity(theta.detach(), stage_active_words, 2000, diag_generator)
        prev_coh = None
        for epoch in range(epochs_for_stage):
            perm = torch.randperm(n_stage_pairs, generator=perm_generator)
            total_coh, total_disp, n_batches = 0.0, 0.0, 0
            for start in range(0, n_stage_pairs, batch_size):
                batch_idx = perm[start:start + batch_size]
                idx_i, idx_j = stage_pairs_i[batch_idx], stage_pairs_j[batch_idx]

                l_coh = coherence_loss(theta, idx_i, idx_j)
                l_disp = dispersion_loss(theta, stage_active_words)
                loss = l_coh + lambda_disp * l_disp

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_coh += l_coh.item()
                total_disp += l_disp.item()
                n_batches += 1

            avg_coh = total_coh / n_batches
            cos_sim_active = measure_pair_similarity(theta.detach(), stage_active_words, 2000, diag_generator)
            if verbose:
                print(f"  palier {stage} epoch {epoch:2d}  L_coherence={avg_coh:.4f}  "
                      f"L_dispersion={total_disp/n_batches:.4f}  "
                      f"cos_sim(actifs)={cos_sim_active:.4f}  (garde-fou<{DISPERSION_GUARD_COS}, bruit={cos_sim_init:.4f})")
            if cos_sim_active >= DISPERSION_GUARD_COS:
                if verbose:
                    print(f"  ⚠️ Garde-fou dépassé au palier {stage}, epoch {epoch} -- arrêt.")
                stopped = True
                break
            # 2026-10-09 (correctif) : plus d'arrêt anticipé sur "stabilisation"
            # -- aux paliers precoces (peu de paires/lots), la variation de
            # L_coherence par epoch est naturellement minuscule (pas un signe
            # de convergence, juste peu de pas de gradient par epoch),
            # declenchait un arret apres 1-2 epochs bien avant d'atteindre le
            # budget de pas vise. Le budget de pas (epochs_for_stage, calcule
            # plus haut) EST deja le critere d'arret pour ce palier.
            prev_coh = avg_coh
        if stopped:
            break

    return theta.detach()


if __name__ == "__main__":
    theta_final = train_lexical_phase_table_curriculum()
    out_path = "docs/results/lexical_phase_table_curriculum.pt"
    torch.save(theta_final, out_path)
    print(f"\nTable de phase curriculum sauvegardée : {out_path}")
