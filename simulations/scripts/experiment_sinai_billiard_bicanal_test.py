"""Test bicanal -- mesure numerique de la contamination presence/phase dans
la lecture hebbienne du billard de Sinai (2026-10-23).

Suite de la discipline du 2026-10-23 (reponse a Gemini sur la proposition
bloc 2x2) : au lieu de verifier la contamination seulement par le calcul
algebrique du produit quaternionique (p0q0-p.q, cas jouet), ce script la
mesure directement sur les donnees reelles du billard chaotique deja
construites (`experiment_sinai_billiard_encoding.py`), sur ~200 exemples.

Principe du test : dans W@xi_query = Sum_i c_i * xi_effet_i (c_i=
<xi_cause_i|xi_query> complexe, xi_effet_i reel-positif pur puisque la
vitesse finale est ignoree a l'effet -- phase=1), deux lectures possibles de
la "presence" au pixel n :
  presence_naive_n   = |Sum_i c_i * A_effet_i_n|   (lecture standard, |W@xi_query|)
  presence_separee_n = Sum_i |c_i| * A_effet_i_n   (magnitude du lien, phase ignoree)
Par inegalite triangulaire, presence_naive <= presence_separee partout, avec
egalite ssi tous les c_i actifs a ce pixel partagent la meme phase.
L'ecart mesure la masse de presence perdue par interference destructive
entre exemples d'entrainement -- exactement la contamination predite par le
calcul quaternionique (p0q0-p.q), mesuree ici numeriquement.

PORTEE : reutilise build_training_set/build_coherent_state (deja valides)
  -- nouveaute : la comparaison presence_naive vs presence_separee.
"""
import math
import sys

import torch

sys.path.insert(0, ".")
from scripts.experiment_sinai_billiard_encoding import build_coherent_state, build_training_set


def compute_presence_channels(train_pairs, xi_query):
    """Retourne (presence_naive, presence_separee, cs) -- cs =
    <xi_cause_i|xi_query> pour chaque exemple, dans l'ordre de train_pairs."""
    cs = torch.stack([(xi_cause.conj() @ xi_query) for xi_cause, _, _, _ in train_pairs])
    a_effets = torch.stack([xi_effet.real for _, xi_effet, _, _ in train_pairs])  # (M, N), reel

    max_imag = max(xi_effet.imag.abs().max().item() for _, xi_effet, _, _ in train_pairs)
    assert max_imag < 1e-10, (
        f"xi_effet n'est pas reel pur (max|imag|={max_imag:.2e}) -- hypothese invalide, "
        "le test ne porte plus sur ce qu'il pretend mesurer")

    z_naive = (cs.unsqueeze(1) * a_effets.to(torch.complex128)).sum(dim=0)  # (N,), complexe
    presence_naive = z_naive.abs()
    presence_separee = (cs.abs().unsqueeze(1) * a_effets).sum(dim=0)  # (N,), reel

    return presence_naive, presence_separee, cs


if __name__ == "__main__":
    x0, y0 = -8.0, 0.3
    theta0 = 0.3
    speed = 1.0
    delta_theta = 0.01
    t1 = 100.0
    n_train = 200

    print("=== Test bicanal -- contamination presence/phase sur le billard de Sinai ===\n")

    train_pairs = build_training_set(x0, y0, theta0, speed, delta_theta, t1, n_train, seed=0)

    vx_q, vy_q = speed * math.cos(theta0), speed * math.sin(theta0)
    xi_query = build_coherent_state(x0, y0, vx_q, vy_q)

    presence_naive, presence_separee, cs = compute_presence_channels(train_pairs, xi_query)

    mass_naive = presence_naive.sum().item()
    mass_separee = presence_separee.sum().item()
    perte_relative = 1.0 - mass_naive / mass_separee

    print(f"Masse totale presence_naive   (|Sum c_i*A_i|) = {mass_naive:.6f}")
    print(f"Masse totale presence_separee (Sum |c_i|*A_i) = {mass_separee:.6f}")
    print(f"Perte relative par interference destructive   = {perte_relative * 100:.2f} %")

    seuil = cs.abs().max().item() * 0.01
    actifs = cs.abs() > seuil
    phases_actives = cs[actifs].angle()
    print(f"\nNombre d'exemples actifs (|c_i|>1% du max) : {actifs.sum().item()}/{len(cs)}")
    print(f"Ecart-type des phases des c_i actifs (rad)  : {phases_actives.std().item():.4f}")
    print("  (si ~0 -> phases alignees, peu de contamination attendue ; "
          "si grand -> phases dispersees, interference destructive significative)")

    corr = torch.corrcoef(torch.stack([presence_naive, presence_separee]))[0, 1].item()
    print(f"\nCorrelation pixel-a-pixel (presence_naive, presence_separee) : {corr:.4f}")

    ecart = presence_separee - presence_naive
    idx_max_ecart = ecart.argmax().item()
    print(f"\nPixel de perte maximale : indice={idx_max_ecart}  "
          f"presence_naive={presence_naive[idx_max_ecart].item():.4f}  "
          f"presence_separee={presence_separee[idx_max_ecart].item():.4f}")
