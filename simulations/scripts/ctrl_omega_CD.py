"""Tests C et D (consigne diagonale/frequences propres, 2026-11-04). SANS APPRENTISSAGE.
Convention : psi' = W psi (forme de la dynamique du depot) -> precession portee par Im(diag).
Omega s'ecrit donc i*diag(omega), omega reel : H = Omega + W reste anti-hermitien (conservatif).
Modele (hypothese de travail, a noter) : oscillateurs de Stuart-Landau, saturation |z|^2 (necessaire
pour qu'une phase existe), couplage W = champ moyen reel symetrique, DIAGONALE NULLE
  z_j' = (1 + i w_j - |z_j|^2) z_j + K/(N-1) * sum_{k!=j} z_k          (D)
  z_j' = (1 + i w_j - |z_j|^2) z_j + F e^{i w_ext t}, K=0               (C, repere tournant)
Limites assumees : W n'est PAS la memoire de Hebb apprise (champ moyen) ; V1 et V3 non testables sans
apprentissage (V3 = V2 a l'initialisation) ; test de Kuramoto standard => valide l'outil, pas l'utilite.
Variantes : V0 (w=0), V2 (w ~ N(0, sigma)). N=200, 10 graines appariees (memes tirages de phases initiales).
PREDICTIONS FIXEES AVANT RUN
 D1 : V0 a R(K=0.2) >= 0.9 (pas de transition).
 D2 : V2 : seuil K_c (plus petit K avec R>=0.5) croit strictement avec sigma in {0.25,0.5,1.0}.
 D3 : K_c/sigma in [1.0, 2.5] (theorie de Kuramoto, gaussienne : 2/(pi g(0)) = 1.596 sigma).
 C1 : V0 : part des cellules (w_ext,F) a fraction verrouillee intermediaire (0.05..0.95) = 0.
 C2 : V2 (sigma=0.5) : correlation de Pearson entre fraction mesuree et masse gaussienne theorique
      dans [w_ext-F, w_ext+F] >= 0.9.
Une prediction est fausse si son critere n'est pas satisfait."""
import math, sys, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from math import erf

N, S = 200, 10
rng0 = np.random.default_rng(12345)
phase0 = rng0.uniform(0, 2*np.pi, (S, N))
wdraw = rng0.standard_normal((S, N))          # w = sigma * wdraw (memes tirages pour tous sigma)

def rk4(f, z, dt):
    k1 = f(z); k2 = f(z+0.5*dt*k1); k3 = f(z+0.5*dt*k2); k4 = f(z+dt*k3)
    return z + dt/6*(k1+2*k2+2*k3+k4)

# ---------- Test D ----------
def run_D(sigma, K, T=200.0, dt=0.05):
    w = sigma*wdraw
    z = np.exp(1j*phase0)
    def f(z):
        m = z.mean(axis=1, keepdims=True)
        coup = K/(N-1)*(N*m - z)               # somme sur k != j : diagonale nulle exacte
        return (1 + 1j*w - np.abs(z)**2)*z + coup
    n = int(T/dt); Rs = []
    for i in range(n):
        z = rk4(f, z, dt)
        if i >= int(0.75*n):
            Rs.append(np.abs(np.exp(1j*np.angle(z)).mean(axis=1)))
    return np.mean(Rs, axis=0)                 # (S,) R par graine
Ks = np.round(np.arange(0.0, 3.01, 0.1), 2)
sigmas = {"V0": 0.0, "V2 s=0.25": 0.25, "V2 s=0.5": 0.5, "V2 s=1.0": 1.0}
Rmap = {}
for name, s in sigmas.items():
    Rmap[name] = np.array([run_D(s, K) for K in Ks])   # (nK, S)
    print(f"[D] {name} fait", flush=True)
def kc(Rm):
    r = Rm.mean(axis=1)
    idx = np.where(r >= 0.5)[0]
    if len(idx) == 0: return float("nan")
    i = idx[0]
    if i == 0: return float(Ks[0])
    return float(Ks[i-1] + (0.5-r[i-1])/(r[i]-r[i-1])*(Ks[i]-Ks[i-1]))
print("\n=== TEST D ===")
iK02 = list(Ks).index(0.2)
print(f"R(K=0.2) V0 = {Rmap['V0'][iK02].mean():.3f}   (D1 : >=0.9)")
kcs = {}
for name in list(sigmas)[1:]:
    kcs[name] = kc(Rmap[name]); s = sigmas[name]
    print(f"{name}: K_c={kcs[name]:.2f}  K_c/sigma={kcs[name]/s:.2f}  (theorie 1.60)  "
          f"R a K=3 = {Rmap[name][-1].mean():.2f} +- {Rmap[name][-1].std(ddof=1)/math.sqrt(S):.2f}")
v = [kcs[k] for k in kcs]
D1 = Rmap['V0'][iK02].mean() >= 0.9
D2 = v[0] < v[1] < v[2]
D3 = all(1.0 <= kcs[k]/sigmas[k] <= 2.5 for k in kcs)
print(f"D1={'OK' if D1 else 'ECHEC'}  D2={'OK' if D2 else 'ECHEC'}  D3={'OK' if D3 else 'ECHEC'}")

# ---------- Test C ----------
def run_C(sigma, wext, F, T=300.0, dt=0.05):
    w = sigma*wdraw
    u = np.exp(1j*phase0)                       # repere tournant a w_ext
    def f(u):
        return (1 + 1j*(w - wext) - np.abs(u)**2)*u + F
    n = int(T/dt); acc = np.zeros((S, N), dtype=complex); cnt = 0
    for i in range(n):
        u = rk4(f, u, dt)
        if i >= int(0.7*n):
            acc += np.exp(1j*np.angle(u)); cnt += 1
    locked = np.abs(acc/cnt) >= 0.95            # phase relative au forcage stable
    return locked.mean(axis=1)                  # (S,)
wexts = np.round(np.linspace(-2, 2, 41), 3)
Fs = [0.05, 0.1, 0.2, 0.4, 0.8]
def theory(sigma, wext, F):                     # masse gaussienne dans [wext-F, wext+F]
    cdf = lambda x: 0.5*(1+erf(x/(sigma*math.sqrt(2))))
    return cdf(wext+F) - cdf(wext-F)
res = {}
for name, s in (("V0", 0.0), ("V2 s=0.5", 0.5)):
    res[name] = np.array([[run_C(s, we, F).mean() for we in wexts] for F in Fs])  # (nF, nw)
    print(f"[C] {name} fait", flush=True)
print("\n=== TEST C ===")
v0 = res["V0"]; inter0 = np.mean((v0 > 0.05) & (v0 < 0.95))
print(f"V0 : part des cellules a fraction intermediaire = {inter0:.3f}  (C1 : =0)")
th = np.array([[theory(0.5, we, F) for we in wexts] for F in Fs]); m = res["V2 s=0.5"]
rho = np.corrcoef(th.ravel(), m.ravel())[0, 1]
inter2 = np.mean((m > 0.05) & (m < 0.95))
print(f"V2 s=0.5 : part intermediaire = {inter2:.3f} ; Pearson(mesure, theorie) = {rho:.3f}  (C2 : >=0.9)")
C1 = inter0 == 0; C2 = rho >= 0.9
print(f"C1={'OK' if C1 else 'ECHEC'}  C2={'OK' if C2 else 'ECHEC'}")

# ---------- figure ----------
fig, ax = plt.subplots(1, 3, figsize=(16, 4.3))
for name, s in sigmas.items(): ax[0].plot(Ks, Rmap[name].mean(axis=1), label=name)
ax[0].axhline(0.5, ls=":", c="gray"); ax[0].set_xlabel("K"); ax[0].set_ylabel("R"); ax[0].set_title("D : R(K)"); ax[0].legend()
for a, (name, mm) in zip(ax[1:], res.items()):
    im = a.imshow(mm, origin="lower", aspect="auto", vmin=0, vmax=1,
                  extent=[wexts[0], wexts[-1], 0, len(Fs)])
    a.set_yticks(np.arange(len(Fs))+0.5); a.set_yticklabels(Fs)
    a.set_xlabel("w_ext"); a.set_ylabel("F"); a.set_title(f"C : fraction verrouillee, {name}")
fig.colorbar(im, ax=ax[2]); fig.tight_layout()
out = sys.argv[1] if len(sys.argv) > 1 else "ctrl_omega_CD.png"
fig.savefig(out, dpi=120); print("figure :", out)
np.savez(out.replace(".png", ".npz"), Ks=Ks, wexts=wexts, Fs=Fs,
         **{"D_"+k: v for k, v in Rmap.items()}, **{"C_"+k: v for k, v in res.items()})
