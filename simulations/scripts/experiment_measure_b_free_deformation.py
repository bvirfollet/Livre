"""Mesure B -- interpolation de déformation libre A→B, sans groupe de Lie
externe (2026-10-10, protocole Gémini, validé par Bertrand).

Hypothèse testée : dans span(z_A,z_B) (base orthonormée {e1,e2} par
Gram-Schmidt), l'opérateur minimal H=i(e2·e1†-e1·e2†) (rotation de
pseudo-spin, type Pauli-Y) engendre la GÉODÉSIQUE DE FUBINI-STUDY entre
les deux rayons d'état -- confinement EXACT par construction (H est nul
hors de span(e1,e2)), contrairement au couplage croisé hebbien brut du
premier spike chiral raté (`build_chiral_generator`,
`experiment_hopfield_chiral_sequence.py`), qui n'a aucune garantie de
confinement spectral.

Témoin négatif : on fait tourner le MÊME protocole de mesure sur les
deux générateurs (confiné vs hebbien brut) pour que le critère de
confinement (P_utile, garanti trivialement pour le confiné) devienne
informatif PAR COMPARAISON -- démontre la fuite spectrale de l'un face
au confinement de l'autre, plutôt que de mesurer un critère tautologique
isolément.

Trois métriques endogènes (sans vérité-terrain externe) :
  C(t)       = ||z(t)||^2 / N                (conservation de norme)
  m_A(t)     = |<z_A|z(t)>|^2 / N^2          (recouvrement avec A)
  m_B(t)     = |<z_B|z(t)>|^2 / N^2          (recouvrement avec B)
  P_utile(t) = m_A(t) + m_B(t)                (confinement au corridor A-B)

PORTÉE: réutilise `generate_random_phasor_patterns` (validé) pour A,B ;
  `delta_E`/mécanisme de saut de Born (validés) pour le canal
  dissipatif K_ana du test de robustesse.
"""
import math
import sys

import torch

sys.path.insert(0, ".")
from scripts.experiment_hopfield_hermitian_capacity import (
    generate_random_phasor_patterns, delta_E)

N_NODES = 100


def build_confined_generator(z_a, z_b):
    """H=i(e2·e1†-e1·e2†) -- geodesique de Fubini-Study entre les rayons
    [z_A] et [z_B] sur CP^{N-1}. {e1,e2} = base orthonormee de
    span(z_A,z_B) par Gram-Schmidt. Confinement EXACT : H=0 hors de ce
    sous-espace (verifie par construction, pas empiriquement)."""
    e1 = z_a / z_a.norm()
    proj = (e1.conj() @ z_b) * e1
    e2_raw = z_b - proj
    e2 = e2_raw / e2_raw.norm()
    h = 1j * (torch.outer(e2, e1.conj()) - torch.outer(e1, e2.conj()))
    herm_err = (h - h.conj().T).abs().max().item()
    return h, herm_err, e1, e2


def build_naive_crosscoupling_generator(z_a, z_b, n_nodes=N_NODES):
    """Temoin negatif -- couplage croise hebbien BRUT (meme formule que
    le premier spike chiral rate, `build_chiral_generator`, T=2),
    AUCUNE garantie de confinement spectral (z_a,z_b pas orthogonalises,
    diaphonie residuelle ~1/sqrt(N) pour des motifs aleatoires)."""
    za_n = z_a / z_a.norm()
    zb_n = z_b / z_b.norm()
    term = torch.outer(zb_n, za_n.conj()) - torch.outer(za_n, zb_n.conj())
    h = (1j / (2 * n_nodes)) * term
    herm_err = (h - h.conj().T).abs().max().item()
    return h, herm_err


def trace_trajectory(h, z0, z_a, z_b, t_max, n_points, noise_sigma=0.0, noise_gen=None):
    n = z_a.shape[0]
    eigvals, eigvecs = torch.linalg.eigh(h)
    c0 = eigvecs.conj().T @ z0
    t_values = [t_max * i / (n_points - 1) for i in range(n_points)]
    trace = []
    for t in t_values:
        c_t = c0 * torch.exp(-1j * eigvals * t)
        z_t = eigvecs @ c_t
        if noise_sigma > 0 and noise_gen is not None:
            theta = torch.angle(z_t)
            noise = torch.randn(z_t.shape[0], generator=noise_gen) * noise_sigma
            z_t = z_t.abs() * torch.exp(1j * (theta + noise))
        c_norm = z_t.norm().item() ** 2 / n
        m_a = (z_a.conj() @ z_t).abs().item() ** 2 / (n ** 2)
        m_b = (z_b.conj() @ z_t).abs().item() ** 2 / (n ** 2)
        trace.append({"t": t, "C": c_norm, "m_A": m_a, "m_B": m_b, "P_utile": m_a + m_b})
    return trace


def run_robustness_with_kana(z_a, z_b, noise_sigma=0.3, k0_beta=31.6602, gamma=8.0,
                              dt_small=0.02, t_max=10.0, seed=0):
    """Injecte du bruit le long de la trajectoire confinee, verifie si le
    canal dissipatif (Born, urgence amorcee par Delta_E) stabilise le
    rappel sur z_B."""
    gen = torch.Generator().manual_seed(seed)
    h, herm_err, e1, e2 = build_confined_generator(z_a, z_b)
    eigvals, eigvecs = torch.linalg.eigh(h)

    z0 = z_a.clone()
    theta = torch.angle(z0)
    noise = torch.randn(z0.shape[0], generator=gen) * noise_sigma
    z0 = z0.abs() * torch.exp(1j * (theta + noise))

    w_targets = torch.stack([z_a / z_a.norm(), z_b / z_b.norm()])
    k0 = max(1e-6, k0_beta * delta_E(z0, h))

    c = eigvecs.conj().T @ z0
    z = z0.clone()
    t_elapsed = 0.0
    while t_elapsed < t_max:
        cc = eigvecs.conj().T @ z
        cc = cc * torch.exp(-1j * eigvals * dt_small)
        z = eigvecs @ cc
        t_elapsed += dt_small

        overlaps_sq = (w_targets.conj() @ (z / z.norm())).abs() ** 2
        p_max = overlaps_sq.max().item()
        rate = k0 * (p_max ** gamma)
        p_jump = 1.0 - math.exp(-rate * dt_small) if rate > 0 else 0.0
        if p_jump > 0 and torch.rand((), generator=gen).item() < p_jump:
            probs = overlaps_sq / overlaps_sq.sum().clamp(min=1e-12)
            drawn_idx = torch.multinomial(probs, 1, generator=gen).item()
            return {"collapsed": True, "t_collapse": t_elapsed,
                    "target": "A" if drawn_idx == 0 else "B", "k0": k0}
    return {"collapsed": False, "t_collapse": None, "target": None, "k0": k0}


def build_w_hebb(z_a, z_b, n_nodes=N_NODES):
    """W_hebb=(z_A z_A† + z_B z_B†)/N, diagonale nulle -- meme convention
    que `build_n_pattern_weights` (src/superposition/patterns.py, deja
    valide partout ailleurs dans ce projet). Represente les "faits"
    memorises (R dans M=R+iI), a coupler au terme cinematique H_trans
    ("interpretation"/transport, I dans M=R+iI -- precision de Bertrand,
    2026-10-10 : "i" est un operateur structurel liant faits et
    interpretation, pas l'unite imaginaire au sens calculatoire strict)."""
    w = (torch.outer(z_a, z_a.conj()) + torch.outer(z_b, z_b.conj())) / n_nodes
    w.fill_diagonal_(0.0)
    return w


def trace_trajectory_general(h, z0, z_a, z_b, t_max, n_points):
    """Variante de `trace_trajectory` pour un generateur NON hermitien
    (2026-10-10, lambda imaginaire -- H_total=H_trans+i*mu*W_hebb est
    anti-hermitien sur son terme W_hebb, l'evolution n'est plus
    unitaire). Utilise la diagonalisation generale (`eig`, pas `eigh`) --
    base propre non orthogonale en general, d'ou l'inverse explicite
    plutot que la transposee conjuguee."""
    n = z_a.shape[0]
    eigvals, eigvecs = torch.linalg.eig(h)
    work_dtype = eigvecs.dtype
    eigvecs_inv = torch.linalg.inv(eigvecs)
    c0 = eigvecs_inv @ z0.to(work_dtype)
    z_a_w, z_b_w = z_a.to(work_dtype), z_b.to(work_dtype)
    t_values = [t_max * i / (n_points - 1) for i in range(n_points)]
    trace = []
    for t in t_values:
        c_t = c0 * torch.exp(-1j * eigvals * t)
        z_t = eigvecs @ c_t
        c_norm = z_t.norm().item() ** 2 / n
        m_a = (z_a_w.conj() @ z_t).abs().item() ** 2 / (n ** 2)
        m_b = (z_b_w.conj() @ z_t).abs().item() ** 2 / (n ** 2)
        trace.append({"t": t, "C": c_norm, "m_A": m_a, "m_B": m_b, "P_utile": m_a + m_b})
    return trace


def sweep_mu_imaginary_coupling(z_a, z_b, mus, t_max=math.pi / 2, n_points=200):
    """H_total=H_trans+i*mu*W_hebb (2026-10-10, demande Bertrand) -- mu
    REEL, le couplage lui-meme devient imaginaire pur (W_hebb est
    hermitien, i*mu*W_hebb est donc ANTI-hermitien) : H_total cesse
    d'etre hermitien, l'evolution n'est plus unitaire -- un canal de
    gain/perte introduit directement par la memoire elle-meme, pas par
    le mecanisme de collapse stochastique externe (K_ana/Born) deja
    utilise ailleurs. Rejoint le formalisme de Lindblad deja present
    dans l'annexe du manuscrit (dissipateur = partie anti-hermitienne)."""
    h_trans, _, e1, e2 = build_confined_generator(z_a, z_b)
    w_hebb = build_w_hebb(z_a, z_b)
    results = []
    for mu in mus:
        h_total = h_trans + 1j * mu * w_hebb
        herm_err = (h_total - h_total.conj().T).abs().max().item()
        trace = trace_trajectory_general(h_total, z_a, z_a, z_b, t_max, n_points)
        norm_vals = [p["C"] for p in trace]
        m_a_vals = [p["m_A"] for p in trace]
        m_b_vals = [p["m_B"] for p in trace]
        results.append({
            "mu": mu, "herm_err": herm_err,
            "norm_initial": norm_vals[0], "norm_final": norm_vals[-1],
            "norm_min": min(norm_vals), "norm_max": max(norm_vals),
            "m_a_final": m_a_vals[-1], "m_b_final": m_b_vals[-1],
        })
    return results


def sweep_lambda_coupling(z_a, z_b, lambdas, t_max=math.pi / 2, n_points=200):
    """H_total=H_trans+lambda*W_hebb, lambda croissant depuis 0 -- verifie
    si le confinement/la monotonicite du transfert A->B se degradent a
    mesure que le terme de memoire (W_hebb) est introduit, plutot que de
    supposer que la somme reste bien comportee (lecon du premier spike
    chiral rate)."""
    h_trans, _, e1, e2 = build_confined_generator(z_a, z_b)
    w_hebb = build_w_hebb(z_a, z_b)
    results = []
    for lam in lambdas:
        h_total = h_trans + lam * w_hebb
        herm_err = (h_total - h_total.conj().T).abs().max().item()
        trace = trace_trajectory(h_total, z_a, z_a, z_b, t_max, n_points)
        p_utile_vals = [p["P_utile"] for p in trace]
        m_a_vals = [p["m_A"] for p in trace]
        m_b_vals = [p["m_B"] for p in trace]
        idx_cross = min(range(n_points), key=lambda i: abs(m_a_vals[i] - m_b_vals[i]))
        decreasing_a = all(m_a_vals[i] >= m_a_vals[i + 1] - 1e-9 for i in range(idx_cross))
        increasing_b = all(m_b_vals[i] <= m_b_vals[i + 1] + 1e-9 for i in range(idx_cross))
        results.append({
            "lambda": lam, "herm_err": herm_err,
            "p_utile_min": min(p_utile_vals), "p_utile_max": max(p_utile_vals),
            "m_a_final": m_a_vals[-1], "m_b_final": m_b_vals[-1],
            "monotone_a": decreasing_a, "monotone_b": increasing_b,
            "t_cross": trace[idx_cross]["t"],
        })
    return results


if __name__ == "__main__":
    gen = torch.Generator().manual_seed(0)
    patterns = generate_random_phasor_patterns(N_NODES, 2, gen)
    z_a, z_b = patterns[0], patterns[1]

    print(f"Recouvrement brut |<A|B>|/N = {(z_a.conj()@z_b).abs().item()/N_NODES:.4f}\n")

    h_confined, herm_err_c, e1, e2 = build_confined_generator(z_a, z_b)
    h_naive, herm_err_n = build_naive_crosscoupling_generator(z_a, z_b)
    print(f"Hermiticite -- confine: {herm_err_c:.2e}  naif: {herm_err_n:.2e}\n")

    # t_max=pi/2 : quart de periode naturel du systeme a 2 niveaux (e1->e2
    # exactement a pi/2, cf. diagnostic 2026-10-10 -- t_max=pi depassait B
    # et revenait vers A, faussant la recherche du premier croisement)
    t_max = math.pi / 2
    n_points = 200

    for name, h in [("CONFINE (Fubini-Study)", h_confined), ("NAIF (hebbien brut, temoin)", h_naive)]:
        trace = trace_trajectory(h, z_a, z_a, z_b, t_max, n_points)
        p_utile_vals = [p["P_utile"] for p in trace]
        c_vals = [p["C"] for p in trace]
        print(f"--- {name} ---")
        print(f"  P_utile : min={min(p_utile_vals):.4f}  max={max(p_utile_vals):.4f}  "
              f"(t=0: {p_utile_vals[0]:.4f})")
        print(f"  C(t) (norme/N) : min={min(c_vals):.4f}  max={max(c_vals):.4f}")
        # monotonicite du croisement : m_A decroit, m_B croit jusqu'au point de selle
        m_a_vals = [p["m_A"] for p in trace]
        m_b_vals = [p["m_B"] for p in trace]
        idx_cross = min(range(n_points), key=lambda i: abs(m_a_vals[i] - m_b_vals[i]))
        decreasing_a = all(m_a_vals[i] >= m_a_vals[i+1] - 1e-9 for i in range(idx_cross))
        increasing_b = all(m_b_vals[i] <= m_b_vals[i+1] + 1e-9 for i in range(idx_cross))
        print(f"  croisement a t={trace[idx_cross]['t']:.3f} (m_A=m_B={m_a_vals[idx_cross]:.3f})  "
              f"monotone avant croisement : m_A decroit={decreasing_a}  m_B croit={increasing_b}")
        print()

    print("--- Test de robustesse au bruit + K_ana (generateur confine) ---")
    for sigma in [0.1, 0.3, 0.5, 0.7]:
        n_b, n_a, n_timeout = 0, 0, 0
        for trial in range(20):
            res = run_robustness_with_kana(z_a, z_b, noise_sigma=sigma, seed=trial)
            if not res["collapsed"]:
                n_timeout += 1
            elif res["target"] == "B":
                n_b += 1
            else:
                n_a += 1
        print(f"  sigma={sigma:.1f}  -> B={n_b}/20  A={n_a}/20  timeout={n_timeout}/20")
