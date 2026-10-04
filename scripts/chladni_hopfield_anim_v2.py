"""
Visualisation animée — Isomorphisme Chladni–Hopfield complexe  (v2)
====================================================================
Bertrand Gervais — Géométrie de la Cognition (§7)

Nouveautés v2 :
  - Toutes les paires de modes (6 paires pour N=4)
  - Panneau discriminant enrichi :
      Rouge  ┃ Zéros de tangence   → saut topologique des lignes nodales
      Orange ┃ Inflexions majeures → réorientation du sous-espace des modes
  - Panneau "carte des événements" : timeline de tous les λ_c par paire
  - Heatmap et trajectoire inchangées

Usage :
  python chladni_hopfield_anim_v2.py [--no-precompute]

Dépendances :
  pip install numpy scipy matplotlib
"""

import argparse
import sys
import numpy as np
import matplotlib
matplotlib.use("TkAgg")   # remplacer par Qt5Agg si nécessaire
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.widgets import Slider, Button
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.ndimage import gaussian_filter, minimum_filter, maximum_filter
from itertools import combinations
import warnings
warnings.filterwarnings("ignore")

parser = argparse.ArgumentParser()
parser.add_argument("--no-precompute", action="store_true",
                    help="Calcul à la volée (plus lent mais moins de mémoire)")
args = parser.parse_args()

# ═══════════════════════════════════════════════════════════════
# 1. Paramètres du réseau
# ═══════════════════════════════════════════════════════════════
N = 4

patterns = np.array([
    [+1, +1, -1, -1],
    [+1, -1, +1, -1],
    [+1, -1, -1, +1],
], dtype=float)

np.random.seed(42)
R = np.zeros((N, N))
for p in patterns:
    R += np.outer(p, p)
R /= N
np.fill_diagonal(R, 0)

np.random.seed(13)
A = np.random.randn(N, N);  C_mat = 0.3 * (A + A.T) / 2
B = np.random.randn(N, N);  D_mat = 0.5 * (B + B.T) / 2

np.random.seed(7)
V_ext = np.random.randn(N)
V_ext /= np.linalg.norm(V_ext)
Gamma = 0.4

# ═══════════════════════════════════════════════════════════════
# 2. Suivi des valeurs/vecteurs propres
# ═══════════════════════════════════════════════════════════════
N_LAMBDA = 800
lambda_vals = np.linspace(0.0, 1.6, N_LAMBDA)

def track_eigenvalues():
    tv  = np.zeros((N_LAMBDA, N), dtype=complex)
    tvc = np.zeros((N_LAMBDA, N, N), dtype=complex)
    M0 = R + lambda_vals[0]*C_mat + 1j*lambda_vals[0]*D_mat
    ev, evc = np.linalg.eig(M0)
    order = np.argsort(np.real(ev))
    tv[0] = ev[order];  tvc[0] = evc[:, order]
    for k in range(1, N_LAMBDA):
        M_eff = R + lambda_vals[k]*C_mat + 1j*lambda_vals[k]*D_mat
        ev, evc = np.linalg.eig(M_eff)
        prev = tv[k-1].copy();  assigned = [False]*N
        nv = [None]*N;  nc = [None]*N
        for i in range(N):
            dists = [abs(ev[j]-prev[i]) if not assigned[j] else np.inf
                     for j in range(N)]
            best = int(np.argmin(dists))
            nv[i] = ev[best];  nc[i] = evc[:, best];  assigned[best] = True
        tv[k] = nv;  tvc[k] = np.array(nc).T
    return tv, tvc

print("Calcul des trajectoires de valeurs propres...", flush=True)
tracks_val, tracks_vec = track_eigenvalues()

# ═══════════════════════════════════════════════════════════════
# 3. Discriminants — toutes les paires
# ═══════════════════════════════════════════════════════════════
PAIRS       = list(combinations(range(N), 2))
PAIR_LABELS = [f"μ{i+1}/μ{j+1}" for i,j in PAIRS]
PAIR_COLORS = ['#ff5555','#5599ff','#55cc88','#ffcc44','#cc55ff','#55ddff']

def natural_basis(lam_idx, pi, pj):
    ei = tracks_vec[lam_idx, :, pi]
    ej = tracks_vec[lam_idx, :, pj]
    cols = np.column_stack([ei.real, ei.imag, ej.real, ej.imag])
    U, _, _ = np.linalg.svd(cols, full_matrices=False)
    return U[:, 0], U[:, 1]

def disc_pair(lam_idx, b1, b2, pi, pj):
    def Qmat(k):
        mu = tracks_val[lam_idx, k];  ek = tracks_vec[lam_idx, :, k]
        al = ek.conj()@b1;  be = ek.conj()@b2
        return np.array([[np.real(-0.5*mu*al**2),  np.real(-0.5*mu*al*be)],
                         [np.real(-0.5*mu*al*be),  np.real(-0.5*mu*be**2)]])
    Qi = Qmat(pi);  Qj = Qmat(pj)
    a  = np.linalg.det(Qj)
    adj = np.array([[Qj[1,1],-Qj[0,1]],[-Qj[1,0],Qj[0,0]]])
    b  = np.trace(adj@Qi);  c = np.linalg.det(Qi)
    return b**2 - 4*a*c

print("Calcul des discriminants (toutes paires)...", flush=True)
all_discs = {}
events_zeros    = {}   # λ_c de tangence (rouge)
events_inflect  = {}   # λ_c d'inflexion majeure (orange)

for (pi, pj), lbl in zip(PAIRS, PAIR_LABELS):
    d = np.array([disc_pair(k, *natural_basis(k, pi, pj), pi, pj)
                  for k in range(N_LAMBDA)])
    all_discs[(pi,pj)] = d

    # Zéros
    zeros = []
    for k in range(1, N_LAMBDA):
        if np.sign(d[k]) != np.sign(d[k-1]) and d[k] != d[k-1]:
            lc = lambda_vals[k-1] - d[k-1]*(lambda_vals[k]-lambda_vals[k-1])/(d[k]-d[k-1])
            zeros.append(float(lc))
    events_zeros[(pi,pj)] = zeros

    # Inflexions : pics locaux de |d²disc/dλ²| au-dessus du 90e percentile
    d2 = np.diff(np.diff(d))
    threshold_infl = np.percentile(np.abs(d2), 90)
    infl = []
    for k in range(1, len(d2)-1):
        if (np.abs(d2[k]) > threshold_infl and
            np.abs(d2[k]) > np.abs(d2[k-1]) and
            np.abs(d2[k]) > np.abs(d2[k+1]) and
            not any(abs(lambda_vals[k+1]-z) < 0.03 for z in zeros)):
            infl.append(float(lambda_vals[k+1]))
    events_inflect[(pi,pj)] = infl

    print(f"  {lbl}: zéros={[round(z,4) for z in zeros]}"
          f"  inflexions={[round(i,4) for i in infl[:5]]}", flush=True)

# Paire principale pour la heatmap (μ1/μ2)
pair_i, pair_j = 0, 1

# ═══════════════════════════════════════════════════════════════
# 4. Grille et dynamique
# ═══════════════════════════════════════════════════════════════
GRID_N  = 100
T_RANGE = 2.8
t_ax = np.linspace(-T_RANGE, T_RANGE, GRID_N)
T1, T2 = np.meshgrid(t_ax, t_ax)

def _e_point(lam_idx, b1, b2, t1, t2):
    E = 0.0
    for k in range(N):
        mu = tracks_val[lam_idx,k];  ek = tracks_vec[lam_idx,:,k]
        proj = (ek.conj()@b1)*t1 + (ek.conj()@b2)*t2
        E += np.real(-0.5*mu*proj**2)
    return E

def compute_frame(lam_idx):
    b1, b2 = natural_basis(lam_idx, pair_i, pair_j)

    # Re(E) total et par mode
    E_total = np.zeros((GRID_N, GRID_N))
    for k in range(N):
        mu = tracks_val[lam_idx,k];  ek = tracks_vec[lam_idx,:,k]
        al = ek.conj()@b1;  be = ek.conj()@b2
        E_total += np.real(-0.5*mu*(T1*al + T2*be)**2)

    def E_mode(k):
        mu = tracks_val[lam_idx,k];  ek = tracks_vec[lam_idx,:,k]
        al = ek.conj()@b1;  be = ek.conj()@b2
        return np.real(-0.5*mu*(T1*al + T2*be)**2)

    E_i = E_mode(pair_i)
    E_j = E_mode(pair_j)
    E_sm = gaussian_filter(E_total, sigma=3)

    # Attracteurs / répulseurs
    lmin = (E_sm == minimum_filter(E_sm, size=12))
    lmax = (E_sm == maximum_filter(E_sm, size=12))
    thr = 0.05*(E_sm.max()-E_sm.min())
    att = np.argwhere(lmin & (E_sm < E_sm.mean()-thr))
    rep = np.argwhere(lmax & (E_sm > E_sm.mean()+thr))

    # Trajectoire sous V_ext
    vext_1 = V_ext@b1;  vext_2 = V_ext@b2
    lam = lambda_vals[lam_idx]
    dt = 0.05;  n_steps = 80
    traj = np.zeros((n_steps,2));  traj[0] = [0.3, 0.2]
    for step in range(1, n_steps):
        t1c, t2c = traj[step-1];  dg = 0.05
        Ec  = _e_point(lam_idx, b1, b2, t1c, t2c)
        grd1 = (_e_point(lam_idx,b1,b2,t1c+dg,t2c) - Ec)/dg
        grd2 = (_e_point(lam_idx,b1,b2,t1c,t2c+dg) - Ec)/dg
        t1n = np.clip(t1c + dt*(-grd1 + Gamma*lam*vext_1), -T_RANGE+.1, T_RANGE-.1)
        t2n = np.clip(t2c + dt*(-grd2 + Gamma*lam*vext_2), -T_RANGE+.1, T_RANGE-.1)
        traj[step] = [t1n, t2n]

    return E_total, E_i, E_j, att, rep, traj

# Pré-calcul
N_FRAMES = 60
frame_lam_idx = np.linspace(0, N_LAMBDA-1, N_FRAMES, dtype=int)

if not args.no_precompute:
    print(f"Pré-calcul de {N_FRAMES} frames...", flush=True)
    frames_data = []
    for fi, li in enumerate(frame_lam_idx):
        if fi % 15 == 0:
            print(f"  {fi}/{N_FRAMES}  λ={lambda_vals[li]:.3f}", flush=True)
        frames_data.append(compute_frame(li))
    print("  OK", flush=True)
else:
    frames_data = None

# ═══════════════════════════════════════════════════════════════
# 5. Figure
# ═══════════════════════════════════════════════════════════════
BG = '#0d0d1a'
fig = plt.figure(figsize=(16, 10))
fig.patch.set_facecolor(BG)

gs = fig.add_gridspec(4, 3, left=0.06, right=0.97,
                      top=0.92, bottom=0.13,
                      hspace=0.55, wspace=0.38)

ax_main  = fig.add_subplot(gs[:, :2])      # heatmap principale
ax_disc  = fig.add_subplot(gs[0:2, 2])     # discriminants (double hauteur)
ax_ev    = fig.add_subplot(gs[2, 2])       # carte des événements
ax_re_ev = fig.add_subplot(gs[3, 2])       # Re(μk)

for ax in [ax_main, ax_disc, ax_ev, ax_re_ev]:
    ax.set_facecolor(BG)
    ax.tick_params(colors='#aaaacc', labelsize=7)
    for sp in ax.spines.values():
        sp.set_edgecolor('#333355')

# ── Panneau discriminant ──────────────────────────────────────
for (pi,pj), lbl, col in zip(PAIRS, PAIR_LABELS, PAIR_COLORS):
    d = all_discs[(pi,pj)]
    dmax = np.max(np.abs(d)) + 1e-12
    ax_disc.plot(lambda_vals, d/dmax, color=col, lw=1.2,
                 alpha=0.75, label=lbl)

ax_disc.axhline(0, color='white', lw=0.8, ls=':')

# Zéros (rouge) et inflexions (orange) — toutes paires confondues
_plotted_zero_label = False
_plotted_infl_label = False
for (pi,pj) in PAIRS:
    for z in events_zeros[(pi,pj)]:
        lbl = 'Tangence (zéro)' if not _plotted_zero_label else ""
        ax_disc.axvline(z, color='#ff4444', ls='--', lw=1.4, alpha=0.9, label=lbl)
        _plotted_zero_label = True
    for inf in events_inflect[(pi,pj)]:
        lbl = 'Inflexion (réorientation)' if not _plotted_infl_label else ""
        ax_disc.axvline(inf, color='#ff9922', ls=':', lw=1.1, alpha=0.8, label=lbl)
        _plotted_infl_label = True

ax_disc.set_title("Discriminants det(Qi+tQj) — normalisés",
                  color='#aaaacc', fontsize=8)
ax_disc.set_xlabel("λ", color='#aaaacc', fontsize=7)
ax_disc.legend(fontsize=6, loc='upper right', ncol=2,
               facecolor=BG, edgecolor='#333355', labelcolor='#aaaacc')
ax_disc.grid(alpha=0.2, color='#333355')
ax_disc.set_xlim(0, 1.6)
lambda_line_disc = ax_disc.axvline(0, color='yellow', lw=1.5, zorder=10)

# ── Carte des événements (timeline) ──────────────────────────
ax_ev.set_facecolor(BG)
ax_ev.set_yticks(range(len(PAIRS)))
ax_ev.set_yticklabels(PAIR_LABELS, color='#aaaacc', fontsize=7)
ax_ev.set_xlim(0, 1.6)
ax_ev.set_ylim(-0.5, len(PAIRS)-0.5)
ax_ev.set_xlabel("λ", color='#aaaacc', fontsize=7)
ax_ev.set_title("Carte des événements topologiques", color='#aaaacc', fontsize=8)
ax_ev.grid(alpha=0.15, color='#333355', axis='x')
ax_ev.tick_params(colors='#aaaacc', labelsize=7)
for sp in ax_ev.spines.values(): sp.set_edgecolor('#333355')

for row, ((pi,pj), col) in enumerate(zip(PAIRS, PAIR_COLORS)):
    for z in events_zeros[(pi,pj)]:
        ax_ev.axvline(z, color='#ff4444', lw=0.8, alpha=0.5)
        ax_ev.plot(z, row, 'D', color='#ff4444', ms=7, zorder=5)
    for inf in events_inflect[(pi,pj)]:
        ax_ev.plot(inf, row, 's', color='#ff9922', ms=5, zorder=4, alpha=0.8)

legend_ev = [
    Line2D([0],[0], marker='D', color='#ff4444', ms=7, ls='', label='Tangence (zéro)'),
    Line2D([0],[0], marker='s', color='#ff9922', ms=5, ls='', label='Inflexion'),
]
ax_ev.legend(handles=legend_ev, fontsize=6, loc='upper right',
             facecolor=BG, edgecolor='#333355', labelcolor='#aaaacc')
lambda_line_ev_card = ax_ev.axvline(0, color='yellow', lw=1.5, zorder=10)

# ── Re(μk) ───────────────────────────────────────────────────
colors_vp = ['#4488ff','#ff8844','#44cc88','#cc44cc']
for k in range(N):
    ax_re_ev.plot(lambda_vals, np.real(tracks_val[:,k]),
                  color=colors_vp[k], lw=1.3, label=f'μ{k+1}')
ax_re_ev.set_title("Re(μk)", color='#aaaacc', fontsize=8)
ax_re_ev.set_xlabel("λ", color='#aaaacc', fontsize=7)
ax_re_ev.legend(fontsize=6, ncol=2, loc='upper left',
                facecolor=BG, edgecolor='#333355', labelcolor='#aaaacc')
ax_re_ev.grid(alpha=0.2, color='#333355')
ax_re_ev.set_xlim(0, 1.6)
lambda_line_rev = ax_re_ev.axvline(0, color='yellow', lw=1.5, zorder=10)

# ── Heatmap principale ───────────────────────────────────────
def get_frame_data(fi):
    if frames_data is not None:
        return frames_data[fi]
    return compute_frame(frame_lam_idx[fi])

E_total, E_i, E_j, att, rep, traj = get_frame_data(0)
vmax0 = np.percentile(np.abs(E_total), 96) + 1e-6

im = ax_main.imshow(E_total, origin='lower',
                    extent=[-T_RANGE,T_RANGE,-T_RANGE,T_RANGE],
                    cmap='RdBu_r', vmin=-vmax0, vmax=vmax0,
                    alpha=0.85, aspect='auto')

cont_tot = ax_main.contour(t_ax, t_ax, E_total, levels=[0.],
                            colors='white', linewidths=1.6, alpha=0.9)
cont_i   = ax_main.contour(t_ax, t_ax, E_i, levels=[0.],
                            colors='#88ccff', linewidths=1.2,
                            linestyles='--', alpha=0.7)
cont_j   = ax_main.contour(t_ax, t_ax, E_j, levels=[0.],
                            colors='#ffcc88', linewidths=1.2,
                            linestyles=':', alpha=0.7)

scat_att   = ax_main.scatter([],[],marker='v',s=130,color='#00ffaa',zorder=5)
scat_rep   = ax_main.scatter([],[],marker='^',s=130,color='#ff4444',zorder=5)
traj_line, = ax_main.plot([],[],color='white',lw=1.5,alpha=0.85,zorder=6)
traj_pt,   = ax_main.plot([],[],',',color='yellow',ms=9,zorder=7)
traj_st,   = ax_main.plot([],[],',',color='#88ff88',ms=8,zorder=7)

ax_main.set_xlim(-T_RANGE, T_RANGE);  ax_main.set_ylim(-T_RANGE, T_RANGE)
ax_main.set_xlabel("t₁  (amplitude)", color='#aaaacc', fontsize=9)
ax_main.set_ylabel("t₂  (phase)", color='#aaaacc', fontsize=9)
title_main = ax_main.set_title(
    f"Re(E)  —  λ = {lambda_vals[0]:.3f}",
    color='white', fontsize=11, fontweight='bold')
crit_txt = ax_main.text(
    0.02, 0.03, "", transform=ax_main.transAxes,
    color='#ff4444', fontsize=8, fontweight='bold',
    bbox=dict(boxstyle='round,pad=0.3', facecolor='#1a0000', alpha=0.8))

cbar = fig.colorbar(im, ax=ax_main, fraction=0.025, pad=0.01)
cbar.ax.tick_params(colors='#aaaacc', labelsize=7)
cbar.set_label("Re(E)", color='#aaaacc', fontsize=8)

legend_main = [
    Line2D([0],[0],color='white',lw=1.6,label='Re(E_tot)=0'),
    Line2D([0],[0],color='#88ccff',lw=1.2,ls='--',label=f'Re(E_{pair_i+1})=0'),
    Line2D([0],[0],color='#ffcc88',lw=1.2,ls=':',label=f'Re(E_{pair_j+1})=0'),
    Line2D([0],[0],marker='v',color='#00ffaa',ms=7,ls='',label='Attracteurs'),
    Line2D([0],[0],marker='^',color='#ff4444',ms=7,ls='',label='Répulseurs'),
    Line2D([0],[0],color='white',lw=1.5,alpha=0.85,label='Trajectoire s(t)'),
]
ax_main.legend(handles=legend_main,loc='upper right',fontsize=7,
               facecolor=BG,edgecolor='#333355',labelcolor='#aaaacc')

# ── Annotation des événements sur la heatmap ──────────────────
# Collecte tous les λ_c (zéros + inflexions) pour les annoter
all_zero_lams  = sorted(set(round(z,4) for (pi,pj) in PAIRS
                             for z in events_zeros[(pi,pj)]))
all_infl_lams  = sorted(set(round(z,4) for (pi,pj) in PAIRS
                             for z in events_inflect[(pi,pj)]))

# ═══════════════════════════════════════════════════════════════
# 6. Mise à jour
# ═══════════════════════════════════════════════════════════════
def update(fi):
    global cont_tot, cont_i, cont_j
    li  = frame_lam_idx[fi]
    lam = lambda_vals[li]
    E_total, E_i, E_j, att, rep, traj = get_frame_data(fi)

    vmax = np.percentile(np.abs(E_total), 96) + 1e-6
    im.set_data(E_total);  im.set_clim(-vmax, vmax)

    for c in cont_tot.collections: c.remove()
    for c in cont_i.collections:   c.remove()
    for c in cont_j.collections:   c.remove()

    cont_tot = ax_main.contour(t_ax,t_ax,E_total,levels=[0.],
                                colors='white',linewidths=1.6,alpha=0.9)
    cont_i   = ax_main.contour(t_ax,t_ax,E_i,levels=[0.],
                                colors='#88ccff',linewidths=1.2,
                                linestyles='--',alpha=0.7)
    cont_j   = ax_main.contour(t_ax,t_ax,E_j,levels=[0.],
                                colors='#ffcc88',linewidths=1.2,
                                linestyles=':',alpha=0.7)

    scat_att.set_offsets(np.c_[t_ax[att[:,1]],t_ax[att[:,0]]] if len(att) else np.empty((0,2)))
    scat_rep.set_offsets(np.c_[t_ax[rep[:,1]],t_ax[rep[:,0]]] if len(rep) else np.empty((0,2)))

    traj_line.set_data(traj[:,0], traj[:,1])
    traj_pt.set_data([traj[-1,0]], [traj[-1,1]])
    traj_st.set_data([traj[0,0]],  [traj[0,1]])

    # Indicateurs λ
    for ln in [lambda_line_disc, lambda_line_ev_card, lambda_line_rev]:
        ln.set_xdata([lam, lam])

    # Détection de l'événement le plus proche
    near_zero = any(abs(lam-z) < 0.04 for z in all_zero_lams)
    near_infl = any(abs(lam-z) < 0.04 for z in all_infl_lams)

    if near_zero:
        z_near = min(all_zero_lams, key=lambda z: abs(z-lam))
        # Quelle(s) paire(s) ?
        pairs_at = [lbl for (pi,pj),lbl in zip(PAIRS,PAIR_LABELS)
                    if any(abs(z-z_near)<0.04 for z in events_zeros[(pi,pj)])]
        crit_txt.set_text(f"TANGENCE  λ={z_near:.4f}\n{', '.join(pairs_at)}")
        crit_txt.get_bbox_patch().set_facecolor('#2a0000')
        title_main.set_color('#ff5555')
    elif near_infl:
        i_near = min(all_infl_lams, key=lambda z: abs(z-lam))
        pairs_at = [lbl for (pi,pj),lbl in zip(PAIRS,PAIR_LABELS)
                    if any(abs(z-i_near)<0.04 for z in events_inflect[(pi,pj)])]
        crit_txt.set_text(f"RÉORIENTATION  λ={i_near:.4f}\n{', '.join(pairs_at)}")
        crit_txt.get_bbox_patch().set_facecolor('#1a1000')
        title_main.set_color('#ffaa33')
    else:
        crit_txt.set_text("")
        crit_txt.get_bbox_patch().set_facecolor('#1a0000')
        title_main.set_color('white')

    title_main.set_text(f"Re(E)  —  λ = {lam:.3f}")
    fig.canvas.draw_idle()

update(0)

# ═══════════════════════════════════════════════════════════════
# 7. Widgets
# ═══════════════════════════════════════════════════════════════
ax_sl  = fig.add_axes([0.06, 0.05, 0.58, 0.025])
ax_bp  = fig.add_axes([0.67, 0.043, 0.07, 0.042])
ax_bx  = fig.add_axes([0.76, 0.043, 0.07, 0.042])

ax_sl.set_facecolor('#1a1a2e')
slider = Slider(ax_sl, 'λ', 0.0, 1.6, valinit=0.0, color='#4466aa')
slider.label.set_color('#aaaacc');  slider.valtext.set_color('#aaaacc')

btn_play   = Button(ax_bp, 'Play ▶',  color='#1a1a3a', hovercolor='#2a2a5a')
btn_export = Button(ax_bx, 'Export',  color='#1a1a3a', hovercolor='#2a2a5a')
btn_play.label.set_color('#aaaacc');  btn_export.label.set_color('#aaaacc')

state = {'playing': False, 'fi': 0}
anim_h = [None]

def on_slider(val):
    state['playing'] = False
    btn_play.label.set_text('Play ▶')
    fi = int(np.argmin(np.abs(lambda_vals[frame_lam_idx] - slider.val)))
    state['fi'] = fi
    update(fi)

slider.on_changed(on_slider)

def anim_step(_):
    if not state['playing']: return
    fi = (state['fi']+1) % N_FRAMES
    state['fi'] = fi
    slider.set_val(lambda_vals[frame_lam_idx[fi]])

def on_play(ev):
    state['playing'] = not state['playing']
    btn_play.label.set_text('Pause ⏸' if state['playing'] else 'Play ▶')
    if state['playing']:
        anim_h[0] = animation.FuncAnimation(fig, anim_step,
                                             interval=80, cache_frame_data=False)
    elif anim_h[0]:
        anim_h[0].event_source.stop()

def on_export(ev):
    import os
    d = "chladni_frames_v2";  os.makedirs(d, exist_ok=True)
    print(f"Export → ./{d}/", flush=True)
    for fi in range(N_FRAMES):
        update(fi)
        lam = lambda_vals[frame_lam_idx[fi]]
        fig.savefig(f"{d}/frame_{fi:03d}_lam{lam:.3f}.png",
                    dpi=100, bbox_inches='tight', facecolor=BG)
    print("  Export terminé.", flush=True)

btn_play.on_clicked(on_play)
btn_export.on_clicked(on_export)

fig.suptitle(
    "Isomorphisme Chladni–Hopfield  —  Dynamique des surfaces nodales",
    color='#ccccee', fontsize=11, fontweight='bold', y=0.97)

print("\nFenêtre interactive prête.")
print("  Rouge ┃ Tangence (zéros du discriminant)")
print("  Orange┃ Réorientation (inflexions majeures)")
print("  Slider λ : navigation  |  Play ▶ : animation  |  Export : frames PNG")
plt.show()
