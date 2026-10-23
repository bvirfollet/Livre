"""Spike -- hermitian : faisabilite d'une algebre quaternionique native
pour BERT-H (2026-10-23).

Branche explore/hermitian-quaternion-linear-feasibility, cf. CLAUDE.md.

Question (binaire) : une algebre quaternionique (H, produit de Hamilton
non commutatif) peut-elle etre representee nativement dans PyTorch comme
un tenseur reel de derniere dimension 4, avec un produit DIFFERENTIABLE
(autograd standard, sans dtype dedie -- exactement comme ComplexLinear
l'a fait pour C via des paires (real,imag)) ET une notion de matrice
"hermitienne quaternionique" (H_ij=conj(H_ji)) dont le spectre reste reel
(propriete cruciale deja exploitee en C via eigh/spectre de coherence) ?

Contraintes identifiees a priori :
- Pas de dtype quaternion natif dans PyTorch (meme situation que pour C,
  deja traitee par ComplexLinear via (real,imag)) -- representation
  choisie ici : tenseur (...,4) = (w,x,y,z).
- Le produit de Hamilton est NON COMMUTATIF (p*q != q*p) -- toute couche
  lineaire doit fixer une convention d'ordre (multiplication a gauche ou
  a droite par les poids), a documenter explicitement, pas une ambiguite
  anodine comme en C (ou le produit scalaire-vecteur commute).
- Aucune garantie a priori que la "hermiticite quaternionique" (definie
  par analogie avec C : H_ij = conj_q(H_ji), diagonale = quaternion reel
  pur) preserve une notion de spectre reel -- a verifier, pas supposer.
  Methode de verification : plongement standard H -> M_2(C) (q=a+bi+cj+dk
  -> [[a+bi, c+di],[-c+di, a-bi]]), isomorphisme d'anneaux connu -- si H
  est hermitienne quaternionique, son plongement doit etre hermitien au
  sens C ordinaire (verifiable directement), et ses valeurs propres
  (reelles par hermiticite C) doivent apparaitre par paires identiques
  (chaque valeur propre quaternionique reelle a multiplicite paire dans
  le plongement -- fait mathematique connu, sert de garde-fou de
  coherence : si les valeurs propres n'arrivent PAS par paires, la
  construction du plongement ou de l'hermiticite est buguee).

Protocole de test minimal (3 verifications, cf. template spike) :
  [1] Produit de Hamilton correct -- identites i^2=j^2=k^2=-1, ij=k,
      ji=-k (non-commutativite), verifiees a la main sur des cas N=1/2.
  [2] QuaternionLinear differentiable -- gradient fini et non nul sur un
      cas synthetique (backward direct, pas besoin de gradcheck : les
      operations sont des +/- sur tenseurs reels, differentiables par
      construction -- le risque reel est une erreur de broadcast/forme,
      pas un probleme d'autograd).
  [3] Spectre reel d'une matrice hermitienne quaternionique -- plongement
      C, verification d'hermiticite C, verification de la multiplicite
      paire des valeurs propres (garde-fou de coherence ci-dessus).

PORTEE : ne couvre QUE l'algebre de base (produit, linearite,
  hermiticite/spectre) -- la question de l'auto-attention "Hamilton-
  hermitienne" (l'analogue de HermitianSelfAttention sur H) est
  explicitement HORS SCOPE de ce spike (regle des 2h), a traiter dans
  une etape separee si ce spike passe.

RESULTAT (2026-10-23) : OUI, sans reserve sur les 3 verifications.
  [1] Identites de Hamilton exactes (i^2=j^2=k^2=-1, ij=k, ji=-k,
      non-commutativite confirmee).
  [2] QuaternionLinear (convention : multiplication a GAUCHE par les
      poids, W*x -- a documenter partout en aval, l'autre convention
      donne un resultat different) differentiable nativement, gradients
      finis et non nuls sur x et sur les poids.
  [3] Une matrice "hermitienne quaternionique" (H_ij=conj_q(H_ji),
      diagonale reelle pure) se plonge en une matrice hermitienne C
      ordinaire (verifie exactement), dont le spectre est reel ET
      apparait par paires identiques exactement (garde-fou de
      coherence verifie sur N=6 -- chaque valeur propre quaternionique
      a multiplicite paire dans le plongement C, comme attendu).

  Contrainte confirmee, pas seulement theorique : la non-commutativite
  impose un choix d'ordre explicite (gauche/droite) a chaque couche --
  aucune ambiguite tombee par magie, documentee dans QuaternionLinear.
  Aucune contrainte bloquante trouvee sur l'algebre de base.

DECISION : le feat (reconstruction de ComplexLinear/HermitianSelfAttention
  en veritable QuaternionLinear/attention Hamilton-hermitienne) peut
  demarrer sur cette base algebrique -- reste a concevoir separement
  l'auto-attention elle-meme (hors scope ici) avant de toucher au code
  de production `src/hermitian/`.
"""
import torch


def hamilton_product(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """p,q : (...,4) = (w,x,y,z). Produit de Hamilton p*q, NON COMMUTATIF."""
    pw, px, py, pz = p.unbind(-1)
    qw, qx, qy, qz = q.unbind(-1)
    w = pw * qw - px * qx - py * qy - pz * qz
    x = pw * qx + px * qw + py * qz - pz * qy
    y = pw * qy - px * qz + py * qw + pz * qx
    z = pw * qz + px * qy - py * qx + pz * qw
    return torch.stack([w, x, y, z], dim=-1)


def quaternion_conjugate(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    return torch.stack([w, -x, -y, -z], dim=-1)


def quaternion_to_complex_2x2(q: torch.Tensor) -> torch.Tensor:
    """q : (...,4) -> (...,2,2) complexe, plongement standard H->M_2(C)
    (a+bi+cj+dk -> [[a+bi, c+di],[-c+di, a-bi]])."""
    w, x, y, z = q.unbind(-1)
    a = w + 1j * x
    b = y + 1j * z
    top = torch.stack([a, b], dim=-1)
    bot = torch.stack([-b.conj(), a.conj()], dim=-1)
    return torch.stack([top, bot], dim=-2).to(torch.complex128)


class QuaternionLinear(torch.nn.Module):
    """y = W (x) x, produit de Hamilton, convention MULTIPLICATION A
    GAUCHE par les poids (W*x, pas x*W -- choix documente, l'autre
    convention donnerait un resultat different puisque * est non
    commutatif)."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.randn(out_features, in_features, 4, dtype=torch.float64) * 0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (in_features, 4) -> y: (out_features, 4)
        # somme sur in_features du produit de Hamilton W[o,i]*x[i]
        x_broadcast = x.unsqueeze(0)  # (1, in, 4), broadcast sur "out"
        prod = hamilton_product(self.weight, x_broadcast)  # (out, in, 4)
        return prod.sum(dim=-2)


if __name__ == "__main__":
    print("=== Spike quaternion -- 3 verifications ===\n")

    torch.manual_seed(0)
    results = {}

    # --- Verification 1 : identites de Hamilton ---
    print("--- [1] Identites de Hamilton (i^2=j^2=k^2=-1, ij=k, ji=-k) ---")
    one = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    i = torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=torch.float64)
    j = torch.tensor([0.0, 0.0, 1.0, 0.0], dtype=torch.float64)
    k = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float64)
    neg_one = -one

    checks = {
        "i*i == -1": torch.allclose(hamilton_product(i, i), neg_one),
        "j*j == -1": torch.allclose(hamilton_product(j, j), neg_one),
        "k*k == -1": torch.allclose(hamilton_product(k, k), neg_one),
        "i*j == k": torch.allclose(hamilton_product(i, j), k),
        "j*i == -k": torch.allclose(hamilton_product(j, i), -k),
        "non-commutativite (i*j != j*i)": not torch.allclose(
            hamilton_product(i, j), hamilton_product(j, i)),
    }
    for name, ok in checks.items():
        print(f"  {name} : {'OK' if ok else 'ECHEC'}")
    results["verif1_hamilton_identites"] = all(checks.values())

    # --- Verification 2 : QuaternionLinear differentiable ---
    print("\n--- [2] QuaternionLinear -- gradient fini et non nul ---")
    layer = QuaternionLinear(in_features=5, out_features=3)
    x = torch.randn(5, 4, dtype=torch.float64, requires_grad=True)
    y = layer(x)
    loss = (y ** 2).sum()
    loss.backward()
    grad_x_finite = torch.isfinite(x.grad).all().item()
    grad_x_nonzero = (x.grad.abs().sum() > 0).item()
    grad_w_finite = torch.isfinite(layer.weight.grad).all().item()
    grad_w_nonzero = (layer.weight.grad.abs().sum() > 0).item()
    print(f"  grad_x fini={grad_x_finite} non-nul={grad_x_nonzero}")
    print(f"  grad_weight fini={grad_w_finite} non-nul={grad_w_nonzero}")
    results["verif2_quaternion_linear_differentiable"] = (
        grad_x_finite and grad_x_nonzero and grad_w_finite and grad_w_nonzero)

    # --- Verification 3 : spectre reel d'une matrice hermitienne quaternionique ---
    print("\n--- [3] Spectre d'une matrice hermitienne quaternionique ---")
    N = 6
    m_upper = torch.randn(N, N, 4, dtype=torch.float64)
    h = m_upper.clone()
    for a in range(N):
        for b in range(a + 1, N):
            h[b, a] = quaternion_conjugate(m_upper[a, b])
        h[a, a, 1:] = 0.0  # diagonale = quaternion reel pur

    h_complex_blocks = quaternion_to_complex_2x2(h)  # (N,N,2,2)
    h_embedded = h_complex_blocks.permute(0, 2, 1, 3).reshape(2 * N, 2 * N)

    is_hermitian_c = torch.allclose(h_embedded, h_embedded.conj().T, atol=1e-10)
    print(f"  plongement C hermitien (H == H^dagger) : {'OK' if is_hermitian_c else 'ECHEC'}")

    eigvals = torch.linalg.eigvalsh(h_embedded)
    eigvals_sorted = eigvals.sort().values
    pairs_ok = torch.allclose(eigvals_sorted[0::2], eigvals_sorted[1::2], atol=1e-8)
    print(f"  valeurs propres (2N={2*N}) : {eigvals_sorted.tolist()}")
    print(f"  multiplicite paire (garde-fou) : {'OK' if pairs_ok else 'ECHEC'}")

    results["verif3_spectre_reel_multiplicite_paire"] = is_hermitian_c and pairs_ok

    print("\n=== Resume ===")
    for k_, v in results.items():
        print(f"  {k_} : {'OK' if v else 'ECHEC'}")
    print(f"\nToutes verifications OK : {all(results.values())}")
