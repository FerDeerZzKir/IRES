"""
Ансамбль бустингу й мовної моделі.

Ваги підбираються ПІД ФОРМУЛУ скорингу на out-of-fold прогнозах, а не навпіл
навмання: блоки 1, 2 і 4 — це ранг, блок 3 — значення, і оптимум для них різний.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from model import fit_alpha_on_oof, report_cv
from scoring import CELLS


def blend(oof_a: pd.DataFrame, oof_b: pd.DataFrame, w: float) -> pd.DataFrame:
    """w — вага першої моделі. Обидві в log2."""
    cols = list(CELLS)
    b = oof_b.reindex(oof_a.index)[cols]
    return (oof_a[cols] * w).add(b * (1 - w), fill_value=0.0)


def search_weight(y: pd.DataFrame, oof_a: pd.DataFrame, oof_b: pd.DataFrame,
                  grid=np.arange(0, 1.01, 0.05), verbose=True) -> tuple[float, dict]:
    best_w, best_score, best_alpha = 1.0, -np.inf, None
    for w in grid:
        mix = blend(oof_a, oof_b, float(w))
        alpha = fit_alpha_on_oof(y, mix)
        r = report_cv(y, mix, alpha)
        if r["total_automatic"] > best_score:
            best_w, best_score, best_alpha = float(w), r["total_automatic"], alpha
    if verbose:
        print(f"\nнайкраща вага бустингу: {best_w:.2f}  (LM: {1-best_w:.2f})  → {best_score:.2f}/75")
        if best_w in (0.0, 1.0):
            print("  увага: оптимум на краю — одна з моделей нічого не додає,")
            print("  перевірте, чи її прогнози взагалі осмислені")
    return best_w, {"alpha": best_alpha, "score": best_score}
