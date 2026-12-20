"""
Три перевірки на самообман. Запускати щоразу, коли результат підстрибнув.
Читаються без знання програмування — дивіться лише на вердикт.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from model import IresModel, cross_validate, report_cv
from scoring import CELLS, to_submission, score_submission


def check_1_constant(y: pd.DataFrame) -> bool:
    """Константа ŷ = κ_c. Очікуємо ~0 балів усюди. Інакше зламаний скоринг."""
    print("\n[1] КОНСТАНТНИЙ ПРЕДИКТОР  ŷ = κ_c")
    truth = pd.DataFrame({cfg["col"]: 2.0 ** y[c] for c, cfg in CELLS.items()}, index=y.index)
    const = pd.DataFrame({c: np.full(len(y), cfg["kappa"]) for c, cfg in CELLS.items()},
                         index=y.index)
    r = score_submission(truth, to_submission(const))
    ok = r["total_automatic"] < 2.0
    print(f"    вердикт: {'OK' if ok else 'ПРОБЛЕМА — скоринг рахує щось не те'}")
    return ok


def check_2_shuffled_labels(X: pd.DataFrame, y: pd.DataFrame, groups: pd.Series,
                            seed: int = 0) -> bool:
    """Мітки перемішані. Очікуємо ~0. Якщо модель 'передбачає' — є витік."""
    print("\n[2] ПЕРЕМІШАНІ МІТКИ  (модель не може нічого знати)")
    rng = np.random.default_rng(seed)
    y_shuf = y.iloc[rng.permutation(len(y))].set_axis(y.index)
    oof, _ = cross_validate(X, y_shuf, groups, fit_alpha=False, verbose=False)
    r = report_cv(y_shuf, oof)
    ok = r["total_automatic"] < 8.0
    print(f"    вердикт: {'OK' if ok else 'ПРОБЛЕМА — десь витік даних'}")
    return ok


def check_3_leakage_gap(X: pd.DataFrame, y: pd.DataFrame, groups: pd.Series) -> float:
    """
    Випадковий спліт проти спліту по кластерах. Різниця = розмір витоку
    через схожі послідовності. Готовий абзац для звіту.
    """
    print("\n[3] ВИПАДКОВИЙ СПЛІТ ПРОТИ СПЛІТУ ПО КЛАСТЕРАХ")
    oof_c, _ = cross_validate(X, y, groups, fit_alpha=False, verbose=False)
    honest = report_cv(y, oof_c)["total_automatic"]

    oof_r = pd.DataFrame(np.nan, index=X.index, columns=list(CELLS))
    for tr, te in KFold(5, shuffle=True, random_state=0).split(X):
        oof_r.iloc[te] = IresModel().fit(X.iloc[tr], y.iloc[tr]).predict_log2(X.iloc[te]).values
    naive = report_cv(y, oof_r)["total_automatic"]

    gap = naive - honest
    print(f"\n    чесно (по кластерах): {honest:.1f}   наївно (випадково): {naive:.1f}")
    print(f"    розмір витоку: {gap:+.1f} бала — стільки б ви собі намріяли")
    return gap


def run_all(X: pd.DataFrame, y: pd.DataFrame, groups: pd.Series) -> None:
    print("=" * 62)
    print("ПЕРЕВІРКИ НА САМООБМАН")
    print("=" * 62)
    check_1_constant(y)
    check_2_shuffled_labels(X, y, groups)
    check_3_leakage_gap(X, y, groups)
    print("\n" + "=" * 62)
