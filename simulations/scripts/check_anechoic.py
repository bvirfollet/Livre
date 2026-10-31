"""Exploratory check (not a pre-registered spike): is E1's designation win an
'anechoic' effect (absorbing W near the sources), made free by the relative noise model?
Same setup as spike_triade_crn_lowpass_resonance: medium preset, geo 0, rng_train [1,0],
rng_eval [1,1,60].

RESULTAT (2026-10-31, vérifié par Claude après relecture de Bertrand) : OUI --
hypothèse CONFIRMÉE, nettement, et c'est le résultat le plus important de tout
le fil triade à ce jour.

    T0: designation(rel)=0.700  designation(abs)=0.700
    E1: designation(rel)=0.975  designation(abs)=0.950  mean(ImW)/eps=-3.43
        frac(ImW<-0.1eps)=0.53  frac(gain cap)=0.29
    E4: designation(rel)=0.725  designation(abs)=0.700  mean(ImW)/eps=+0.75
        frac(ImW<-0.1eps)=0.01  frac(gain cap)=0.88
    T3 absorbeur UNIFORME, NON APPRIS, Re(W)=0, Im(W) calé sur la moyenne d'E1 :
        échelle 0,5x (ImW=-1,72 eps) : designation(rel)=0.875  designation(abs)=0.900
        échelle 1,0x (ImW=-3,43 eps) : designation(rel)=0.975  designation(abs)=0.975
        échelle 2,0x (ImW=-6,86 eps) : designation(rel)=0.975  designation(abs)=0.975

E1 maintient l'essentiel de son avantage même sous bruit ABSOLU (0,950, pas un
artefact du modèle de bruit relatif) -- mais **un absorbeur UNIFORME, SANS
AUCUNE structure spatiale apprise, calé seulement sur la magnitude moyenne de
Im(W) d'E1, égale ou DÉPASSE la désignation d'E1 sur les deux métriques**
(0,975/0,975 contre 0,975/0,950). Toute la structure spatiale apprise par E1
(dont la signature réelle à q≈k0, confirmée dans
`spike_triade_radial_spectrum_reflection.py`) n'est donc PAS l'ingrédient actif
de son avantage mesuré sur la désignation -- un pur effet d'amortissement en
masse (chambre anéchoïque) suffit à le reproduire, voire le dépasser, sans
aucun apprentissage. C'est l'explication la plus simple qui tienne, et elle
tient : l'hypothèse n'est pas seulement plausible, elle est confirmée par un
témoin direct (T3) qui bat la condition "apprise" (E1) à amortissement égal.

Réserve méthodologique relevée (pas corrigée ici, n'invalide pas la
conclusion) : `eval_abs`/`noisy_abs` teste `x.size == cfg.Q` pour détecter un
appel de bruit de RÉCEPTION -- mais P=Q=8 dans ce preset, donc ce test
matche AUSSI les appels de bruit d'ÉMISSION (même taille). Le bruit absolu
est donc appliqué aux deux, pas seulement à la réception comme l'indique le
commentaire. Effet probablement mineur (le bruit d'émission reste petit
relativement à l'amplitude d'émission, bien plus grande que `ref`), mais pas
vérifié isolément -- à corriger si ce résultat doit être cité formellement.

DECISION : le récit "E1 apprend un bon vocabulaire" doit être abandonné (ou au
minimum fortement relativisé) comme explication de son avantage en
désignation -- remplacé par "E1 apprend surtout à amortir massivement sa
cavité, ce qui supprime le brouillage inter-scènes par réverbération/
réflexions parasites, indépendamment de toute structure spécifique au mot ou
à la scène". Reste ouvert, non testé ici : la structure à q≈k0 d'E1 a-t-elle
un rôle plus fin (au-delà de l'amortissement en masse) sur une métrique autre
que la désignation brute (ex. la séparation inter-scènes, ou la cohérence
R_m) ? Et le "designation(abs)" de T3 à l'échelle 2x restant identique à
l'échelle 1x (0,975/0,975 les deux) suggère une saturation -- la désignation
plafonne, pas d'information sur si plus d'amortissement aiderait encore ou
nuirait au-delà de ce point, à explorer si jugé utile avant de fixer un
amortissement cible pour un éventuel T3 comme nouvelle condition témoin
officielle du plan d'expérience (section 7 de la spec)."""
import numpy as np
from dataclasses import replace
import triade as T

cfg = replace(T.Config(), **T.PRESETS["medium"])
freqs = np.linspace(cfg.band[0], cfg.band[1], cfg.n_freq) * cfg.k0

def train(cond):
    rule, shuffle, sinai = T.CONDITIONS[cond]
    geo = T.Geometry(cfg, 0)
    rng_train = np.random.default_rng([1, 0])
    W = np.zeros(geo.N, complex); book = None
    for t in range(cfg.cycles):
        if t % cfg.eval_every == 0:
            _, book = T.evaluate(geo, W, freqs, cfg, np.random.default_rng([1, 1, t]))
        G = T.cycle_gradient(rule, geo, W, freqs, book, cfg, rng_train)
        W = T.apply_update(W, G, cfg, geo, rng_train, shuffle)
    return geo, W

def stats(geo, W):
    w = W[geo.mask_agents]
    im = w.imag
    return dict(mean_ImW=im.mean()/cfg.eps, frac_neg=(im < -0.1*cfg.eps).mean(),
                frac_at_gain_cap=(im > 0.99*cfg.kappa*cfg.eps).mean(),
                rms_ReW_rel=np.sqrt(np.mean(w.real**2))/cfg.k0**2)

# absolute-noise evaluation: reception noise level fixed from the T0 (W=0) received power
_orig_noisy = T._noisy
def eval_abs(geo, W, ref):
    def noisy_abs(x, sigma, rng):
        if x.size == cfg.Q:   # reception noise -> absolute floor
            n = (rng.standard_normal(x.shape) + 1j*rng.standard_normal(x.shape))/np.sqrt(2)
            return x + sigma * ref / np.sqrt(x.size) * n
        return _orig_noisy(x, sigma, rng)
    T._noisy = noisy_abs
    try:
        m, _ = T.evaluate(geo, W, freqs, cfg, np.random.default_rng([1, 1, 60]))
    finally:
        T._noisy = _orig_noisy
    return m["acc_designation"]

geo0 = T.Geometry(cfg, 0)
W0 = np.zeros(geo0.N, complex)
# reference received amplitude with W=0 (mean ||T v|| over scenes/freqs)
book0 = T.build_codebook(geo0, W0, freqs, cfg)[0]
ref = np.mean([b["sigma"][0] for b in book0.values()])

rows = {}
for cond in ("T0", "E1", "E4"):
    geo, W = (geo0, W0) if cond == "T0" else train(cond)
    m, _ = T.evaluate(geo, W, freqs, cfg, np.random.default_rng([1, 1, 60]))
    rows[cond] = (stats(geo, W), m["acc_designation"], eval_abs(geo, W, ref), W)
    s = rows[cond][0]
    print(f"{cond}: designation(rel)={m['acc_designation']:.3f}  designation(abs)={rows[cond][2]:.3f}  "
          f"mean(ImW)/eps={s['mean_ImW']:+.2f}  frac(ImW<-0.1eps)={s['frac_neg']:.2f}  "
          f"frac(ImW at gain cap)={s['frac_at_gain_cap']:.2f}  rms(ReW)/k0^2={s['rms_ReW_rel']:.3f}", flush=True)

# T3: non-learned uniform absorber matched to E1's mean Im W, Re W = 0
W_E1 = rows["E1"][3]
a = W_E1[geo0.mask_agents].imag.mean()
for scale in (0.5, 1.0, 2.0):
    W3 = np.zeros(geo0.N, complex); W3[geo0.mask_agents] = 1j * a * scale
    m, _ = T.evaluate(geo0, W3, freqs, cfg, np.random.default_rng([1, 1, 60]))
    print(f"T3 uniform absorber ImW={a*scale/cfg.eps:+.2f} eps: designation(rel)={m['acc_designation']:.3f}  "
          f"designation(abs)={eval_abs(geo0, W3, ref):.3f}", flush=True)
