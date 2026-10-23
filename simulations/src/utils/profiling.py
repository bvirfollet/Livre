"""Mesure du temps par phase de calcul (2026-10-05) — utilitaire neutre,
réutilisable dans tout script de ce projet (entraînement, précompute,
diagnostics), pas spécifique à une seule boucle.

Usage :
    from src.utils.profiling import PhaseTimer
    timer = PhaseTimer()
    with timer.phase("tokenisation"):
        ...
    with timer.phase("precompute_lanczos"):
        ...
    with timer.phase("forward"):
        ...
    with timer.phase("backward"):
        ...
    with timer.phase("optimizer_step"):
        ...
    timer.report()   # tableau : phase | n | temps total | temps moyen | % du total

PORTÉE: mesure le temps CPU mur (perf_counter), pas une analyse fine
  d'opérations internes (pas un profiler type cProfile/torch.profiler) --
  suffisant pour identifier où le temps passe entre grandes étapes
  (tokenisation, précompute, forward, backward, pas d'optimiseur, etc.),
  pas pour optimiser à l'intérieur d'une seule de ces étapes.
"""
import time
from collections import defaultdict
from contextlib import contextmanager


class PhaseTimer:
    def __init__(self):
        self._totals = defaultdict(float)
        self._counts = defaultdict(int)
        self._t_start = time.perf_counter()

    def reset(self):
        """Remet les compteurs à zéro -- utile entre deux runs successifs
        partageant la même instance de PhaseTimer (ex. plusieurs
        configurations lancées dans le même processus)."""
        self._totals = defaultdict(float)
        self._counts = defaultdict(int)
        self._t_start = time.perf_counter()

    @contextmanager
    def phase(self, name):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            elapsed = time.perf_counter() - t0
            self._totals[name] += elapsed
            self._counts[name] += 1

    def report(self, print_fn=print):
        total_wall = time.perf_counter() - self._t_start
        total_measured = sum(self._totals.values())
        print_fn(f"\n=== Temps par phase (mur total={total_wall:.1f}s, mesuré={total_measured:.1f}s) ===")
        print_fn(f"{'phase':>25}  {'n':>8}  {'total(s)':>10}  {'moyenne(ms)':>12}  {'% du mesuré':>12}")
        for name in sorted(self._totals, key=lambda k: -self._totals[k]):
            n = self._counts[name]
            total = self._totals[name]
            mean_ms = (total / n) * 1000 if n else float("nan")
            pct = 100 * total / total_measured if total_measured > 0 else float("nan")
            print_fn(f"{name:>25}  {n:>8}  {total:>10.2f}  {mean_ms:>12.2f}  {pct:>11.1f}%")
        non_mesure = total_wall - total_measured
        if non_mesure > 0:
            pct_nm = 100 * non_mesure / total_wall if total_wall > 0 else float("nan")
            print_fn(f"{'(non mesuré)':>25}  {'':>8}  {non_mesure:>10.2f}  {'':>12}  {pct_nm:>11.1f}%")
