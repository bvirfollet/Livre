"""Diagnostic statique du paysage de l'oracle 9 (graines de calibrage 9910-9912 seulement).

Aucune dynamique quantique : ni évolution sous H0, ni sauts. Seuls la descente de Hopfield (comparateur
classique) et l'algèbre linéaire sur H0 sont calculés.
Sorties : docs/figures/diagnostic_paysage_oracle9.png, docs/results/diagnostic_paysage_oracle9.json
"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import oracle_plaque as o

SEEDS = (9910, 9911, 9912)
W_P = np.array([1.5, 1.5, 1, 1, 1, 1, 1, 1.0])
KAPPA, BETA, SIGMA = 0.05, 16.0, 0.3
ORDER = [0, 6, 1, 7, 2, 3, 4, 5]                      # paires adjacentes
PAIRS = [(0, 6, "A1", "A1′"), (1, 7, "A2", "A2′"), (0, 2, "A1", "m3")]
N_CUES = {0: 50, 1: 50, 6: 100, 7: 100}               # protocole, §3
T = np.linspace(-0.4, 1.4, 721)                        # 0 et 1 = les deux motifs
I0, I1 = int(np.argmin(np.abs(T))), int(np.argmin(np.abs(T - 1)))


def h0(XI):
    return np.diag(KAPPA * o.lam) - (XI * W_P) @ XI.conj().T


def geodesic(a, b):
    ov = np.vdot(a, b)
    if abs(ov) > 1e-12:
        b = b * np.exp(-1j * np.angle(ov))
    ang = np.arccos(np.clip(np.real(np.vdot(a, b)), -1, 1))
    return (np.sin((1 - T) * ang) * a[:, None] + np.sin(T * ang) * b[:, None]) / np.sin(ang)


def barrier(E):
    """Barrière entre les deux puits les plus profonds du chemin (0 s'il n'y a qu'un puits)."""
    mins = [i for i in range(1, len(E) - 1) if E[i] < E[i - 1] and E[i] <= E[i + 1]]
    if len(mins) < 2:
        return dict(n_puits=len(mins), theta_puits=[float(T[i]) for i in mins], barrier_from_a=0.0, barrier_from_b=0.0)
    i, j = sorted(sorted(mins, key=lambda k: E[k])[:2])
    top = E[i:j + 1].max()
    return dict(n_puits=len(mins), theta_puits=[float(T[i]), float(T[j])],
                barrier_from_a=float(top - E[i]), barrier_from_b=float(top - E[j]))


def descent(XI, seed):
    """Taux (juste, fausse, non résolue) par motif sondé ; reconnaissance à |<xi|psi>|^2 > 0,9."""
    mem = o.Mem(XI, w=tuple(W_P), kappa=KAPPA, beta=BETA)
    out = {}
    for c, n in N_CUES.items():
        rng = np.random.default_rng([seed, c])        # mêmes bruits pour tous les delta
        z = rng.normal(size=(o.d, n)) + 1j * rng.normal(size=(o.d, n))
        z /= np.linalg.norm(z, axis=0)
        P, _ = mem.relax(XI[:, [c]] + SIGMA * z, steps=20000, tol=1e-8)
        ov = np.abs(XI.conj().T @ P) ** 2
        found = np.where(ov.max(0) > 0.9, ov.argmax(0), -1)
        out[c] = (float(np.mean(found == c)), float(np.mean((found != c) & (found >= 0))), float(np.mean(found < 0)))
    return out


def rate(res, motifs):
    return np.mean([res[m] for m in motifs], axis=0)


def calibrate(seed, lo=0.2, hi=2.0, iters=12):
    """Dichotomie provisoire sur delta : A' juste à 40 % (fenêtre 20-60 %), A juste >= 90 %."""
    best = None
    for it in range(iters):
        delta = 0.5 * (lo + hi)
        res = descent(o.make(seed, delta)[0], seed)
        ill, base = rate(res, (6, 7))[0], rate(res, (0, 1))[0]
        print(f"  graine {seed} it {it}: delta={delta:.4f} A'={ill:.2f} A={base:.2f}", flush=True)
        ok = 0.2 <= ill <= 0.6 and base >= 0.9
        if ok and (best is None or abs(ill - 0.4) < abs(best[1] - 0.4)):
            best = (delta, float(ill), float(base))
        if abs(ill - 0.4) <= 0.03 or hi - lo < 1e-3:
            break
        lo, hi = (delta, hi) if ill < 0.4 else (lo, delta)
    return best


def analyse(seed, delta):
    XI = o.make(seed, delta)[0]
    H = h0(XI)
    mem = o.Mem(XI, w=tuple(W_P), kappa=KAPPA, beta=BETA)
    paths = {}
    for a, b, na, nb in PAIRS:
        psi = geodesic(XI[:, a], XI[:, b])
        for kind, E in (("H0", np.real(np.sum(psi.conj() * (H @ psi), 0))), ("hopfield", mem.energy(psi))):
            paths[f"{kind} {na}-{nb}"] = dict(E=E, **barrier(E))
    wells_H0 = np.real(np.sum(XI.conj() * (H @ XI), 0))
    wells_hop = mem.energy(XI)
    # base de Löwdin
    G = XI.conj().T @ XI
    g, V = np.linalg.eigh(G)
    E_basis = XI @ (V @ np.diag(g ** -0.5) @ V.conj().T)
    He = E_basis.conj().T @ H @ E_basis
    ev, vec = np.linalg.eigh(He)
    weights = np.abs(vec) ** 2                        # [motif, état propre]
    att, _ = mem.relax(XI[:, [0, 6, 1, 7]], tol=1e-10)    # descente sans bruit depuis le motif
    attract = [dict(depart=o.NAMES[m], recouvrements={o.NAMES[k]: float(abs(np.vdot(XI[:, k], att[:, i])) ** 2)
                    for k in (0, 6, 1, 7)}, E=float(mem.energy(att[:, [i]])[0])) for i, m in enumerate((0, 6, 1, 7))]
    return dict(attract=attract, paths=paths, wells_H0=wells_H0, wells_hop=wells_hop, coupling=np.abs(He),
                eigval=ev, weights=weights, ipr=(weights ** 2).sum(0))


def main():
    print("Descente à delta = 0,6", flush=True)
    at06 = [descent(o.make(s, 0.6)[0], s) for s in SEEDS]
    print("Calibrage provisoire de delta (comparateur classique seul)", flush=True)
    cal = {s: calibrate(s) for s in SEEDS}
    if all(cal.values()):
        delta = float(np.median([c[0] for c in cal.values()]))
    else:
        delta = 0.6
        print("Calibrage non atteint pour au moins une graine : figure à delta = 0,6", flush=True)
    print(f"delta retenu pour la figure : {delta:.4f}", flush=True)
    rates = [descent(o.make(s, delta)[0], s) for s in SEEDS]
    an = [analyse(s, delta) for s in SEEDS]
    figure(an, rates, delta)

    mean = lambda f: np.mean([f(a) for a in an], axis=0)
    summary = dict(
        seeds=SEEDS, delta_figure=delta, delta_calibrage_provisoire=cal,
        descente_delta06={s: {o.NAMES[m]: v for m, v in r.items()} for s, r in zip(SEEDS, at06)},
        descente_delta_figure={s: {o.NAMES[m]: v for m, v in r.items()} for s, r in zip(SEEDS, rates)},
        chemins={k: [{f: v for f, v in a["paths"][k].items() if f != "E"} for a in an] for k in an[0]["paths"]},
        attracteurs_sans_bruit={s: a["attract"] for s, a in zip(SEEDS, an)},
        puits_H0=dict(zip(o.NAMES, mean(lambda a: a["wells_H0"]).round(4).tolist())),
        puits_hopfield=dict(zip(o.NAMES, mean(lambda a: a["wells_hop"]).round(4).tolist())),
        couplages_lowdin=mean(lambda a: a["coupling"]).round(5).tolist(), ordre_motifs=o.NAMES,
        etats_propres=[dict(graine=s, E=a["eigval"].round(4).tolist(), ipr=a["ipr"].round(3).tolist(),
                            poids=a["weights"].round(3).tolist()) for s, a in zip(SEEDS, an)])
    (ROOT / "docs/results/diagnostic_paysage_oracle9.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))

    print("\n== Chemins géodésiques (moyenne des 3 graines)")
    for k, v in summary["chemins"].items():
        for seed, c in zip(SEEDS, v):
            print(f"{k:20s} {seed} puits={c['n_puits']} theta={np.round(c['theta_puits'], 2).tolist()} "
                  f"barrière depuis a={c['barrier_from_a']:.4f} depuis b={c['barrier_from_b']:.4f}")
    print("== Attracteurs (descente sans bruit depuis le motif)")
    for seed, l in summary["attracteurs_sans_bruit"].items():
        for d in l:
            print(seed, d["depart"], {k: round(v, 3) for k, v in d["recouvrements"].items() if v > 0.05}, round(d["E"], 4))
    print("== Descente, delta figure", summary["descente_delta_figure"])
    print("== Puits H0", summary["puits_H0"])
    print("== Puits Hopfield", summary["puits_hopfield"])
    C = np.array(summary["couplages_lowdin"])
    print("== Couplages A1-A1' =", C[0, 6], " A2-A2' =", C[1, 7])
    off = C.copy(); np.fill_diagonal(off, 0); off[0, 6] = off[6, 0] = off[1, 7] = off[7, 1] = 0
    print("   plus grand couplage hors paires =", off.max())
    print("== Éléments diagonaux Löwdin", np.diag(C).round(4))
    a = an[0]
    print(f"== États propres (graine {SEEDS[0]})")
    for k in range(8):
        top = np.argsort(a["weights"][:, k])[::-1][:2]
        print(f"  E={a['eigval'][k]:.4f} IPR={a['ipr'][k]:.3f} "
              + " ".join(f"{o.NAMES[i]}:{a['weights'][i, k]:.3f}" for i in top))


def figure(an, rates, delta):
    BLUE, ORANGE, GREY, INK = "#2a78d6", "#eb6834", "#c3c2b7", "#52514e"
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "axes.titlesize": 9.5})
    fig = plt.figure(figsize=(12, 15), constrained_layout=True)
    top, mid, bot = fig.subfigures(3, 1, height_ratios=[1.35, 1, 1.1])

    top.suptitle("1. Énergie le long des géodésiques (trait : moyenne ; fines : graines)", fontsize=11)
    ax = top.subplots(2, 3, sharex=True, sharey="row")
    for row, (kind, label, col) in enumerate((("H0", "⟨ψ|H₀|ψ⟩ (quantique, linéaire)", BLUE),
                                              ("hopfield", "énergie de Hopfield β = 16 (descente)", ORANGE))):
        for j, (_, _, na, nb) in enumerate(PAIRS):
            x = ax[row, j]
            curves = np.array([a["paths"][f"{kind} {na}-{nb}"]["E"] for a in an])
            for c in curves:
                x.plot(T, c, color=col, lw=0.6, alpha=0.4)
            m = curves.mean(0)
            x.plot(T, m, color=col, lw=2)
            x.plot([0, 1], [m[I0], m[I1]], "o", color=col, ms=7, mec="white", mew=1.5)
            for v in (0, 1):
                x.axvline(v, color=GREY, lw=0.8, zorder=0)
            x.set_title(f"{na} → {nb}")
            info = [a["paths"][f"{kind} {na}-{nb}"] for a in an]
            two = [c for c in info if c["n_puits"] >= 2]
            if two:
                txt = (f"2 puits sur {len(two)}/{len(info)} graines, barrière\n"
                       f"côté {na} : {np.mean([c['barrier_from_a'] for c in two]):.4f}\n"
                       f"côté {nb} : {np.mean([c['barrier_from_b'] for c in two]):.4f}")
            else:
                txt = "un seul puits : pas de barrière"
            x.text(0.5, 0.97, txt, transform=x.transAxes, ha="center", va="top", color=INK, fontsize=8)
            x.margins(y=0.25)
            if j == 0:
                x.set_ylabel(label)
            if row == 1:
                x.set_xlabel("position θ (0 et 1 : les motifs)")

    mid.suptitle(f"2. Puits (8 motifs) et descente de Hopfield, δ = {delta:.3f}", fontsize=11)
    ax = mid.subplots(1, 3, width_ratios=[1.1, 1.1, 1])
    names = [o.NAMES[i] for i in ORDER]
    for x, key, title, col in ((ax[0], "wells_H0", "profondeur −⟨ξ|H₀|ξ⟩", BLUE),
                               (ax[1], "wells_hop", "profondeur −E_Hopfield(ξ)", ORANGE)):
        v = -np.mean([a[key] for a in an], axis=0)[ORDER]
        x.bar(names, v, color=col, width=0.65)
        for i, val in enumerate(v):
            x.text(i, val, f"{val:.2f}", ha="center", va="bottom", color=INK, fontsize=7.5)
        x.set_title(title)
    r = np.array([[np.mean([res[m][k] for res in rates]) for m in (0, 6, 1, 7)] for k in range(3)])
    base = np.zeros(4)
    for k, (lab, col) in enumerate((("juste", BLUE), ("fausse", ORANGE), ("non résolue", GREY))):
        ax[2].bar(["A1", "A1'", "A2", "A2'"], r[k], bottom=base, color=col, label=lab, width=0.65,
                  edgecolor="white", linewidth=1.5)
        base += r[k]
    for i in range(4):
        ax[2].text(i, 1.01, f"{r[0, i]:.2f}", ha="center", va="bottom", color=INK, fontsize=8)
    ax[2].set_title("descente : issues (chiffre : juste)", pad=14)
    ax[2].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3, fontsize=8)

    bot.suptitle(f"3. H₀ sur la base de Löwdin : couplages et états propres (graine {SEEDS[0]} à droite)", fontsize=11)
    ax = bot.subplots(1, 2)
    C = np.mean([a["coupling"] for a in an], axis=0)[np.ix_(ORDER, ORDER)].copy()
    np.fill_diagonal(C, np.nan)
    W = an[0]["weights"][ORDER, :]
    for x, M, title, vmax in ((ax[0], C, "|⟨e_i|H₀|e_j⟩|, i ≠ j (moyenne)", np.nanmax(C)),
                              (ax[1], W, "poids |c_p|² des états propres", 1.0)):
        im = x.imshow(M, cmap="Blues", vmin=0, vmax=vmax)
        x.set_yticks(range(8), names)
        x.set_title(title)
        for i in range(8):
            for j in range(8):
                if not np.isnan(M[i, j]):
                    x.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                           color="white" if M[i, j] > 0.6 * vmax else INK)
        bot.colorbar(im, ax=x, shrink=0.8)
    ax[0].set_xticks(range(8), names)
    ax[1].set_xticks(range(8), [f"{e:.2f}" for e in an[0]["eigval"]], rotation=45)
    ax[1].set_xlabel("énergie de l'état propre")

    out = ROOT / "docs/figures"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "diagnostic_paysage_oracle9.png", dpi=130)


if __name__ == "__main__":
    main()
