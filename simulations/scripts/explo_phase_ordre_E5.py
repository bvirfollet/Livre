"""E5 : l ordre vécu porté par la phase d une mémoire hermitienne (Journal §18). Exploratoire, sans apprentissage ni bruit.

Vecteur propre dominant calculé globalement : approximation numérique provisoire.

Usage : OMP_NUM_THREADS=1 python scripts/explo_phase_ordre_E5.py
"""
import numpy as np
def H(n, aretes, th):
    M = np.zeros((n, n), complex)
    for x, y, w in aretes:
        M[x, y] += w * np.exp(1j * th); M[y, x] += w * np.exp(-1j * th)
    return M
def lire(M):
    v = np.linalg.eigh(M)[1][:, -1]
    grad = -np.imag(np.outer(v.conj(), v))            # gradient de phase
    cour = np.imag(v.conj()[:, None] * M * v[None, :])  # courant
    return grad, cour
def bilan(nom, n, ar, th):
    g, c = lire(H(n, ar, th))
    R = g + c
    ok = sum(R[x, y] > 1e-9 for x, y, _ in ar)
    print(f"  θ={np.degrees(th):4.0f}°  {nom:28s} précédences vécues conservées {ok}/{len(ar)}"
          f"   |gradient| max {max(abs(g[x,y]) for x,y,_ in ar):.3f}  |courant| max {max(abs(c[x,y]) for x,y,_ in ar):.3f}")
    return R
for deg in (10, 20, 30, 45):
    th = np.radians(deg)
    R = bilan("chaîne de 7", 7, [(i, i+1, 1) for i in range(6)], th)
    d = {k: [R[x, x+k] for x in range(1, 6-k+0) if x+k <= 5] for k in (1, 2, 3, 4)}
    print("        chaîne, paires intérieures : marge moyenne par distance", {k: round(float(np.mean(v)), 3) for k, v in d.items()},
          "min", {k: round(float(np.min(v)), 3) for k, v in d.items()})
    bilan("cycle de 3", 3, [(0,1,1),(1,2,1),(2,0,1)], th)
    bilan("cycle de 5", 5, [(i,(i+1)%5,1) for i in range(5)], th)
    bilan("cycle de 3 + queue de 3", 6, [(0,1,1),(1,2,1),(2,0,1),(2,3,1),(3,4,1),(4,5,1)], th)
    bilan("raccourci a→d sur chaîne", 5, [(0,1,1),(1,2,1),(2,3,1),(3,4,1),(0,3,1)], th)
    bilan("cycle inégal (poids 1,1,0,2)", 3, [(0,1,.2),(1,2,1),(2,0,1)], th)
