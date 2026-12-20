"""
Модель. Прогноз розкладений на дві частини:

    y_c  =  m   +   d_c
            ^       ^
            сила    відхилення для типу клітини c

m   — одна модель на середню активність (працює на блоки 1-3)
d_c — три моделі на відхилення від середнього (працює на блок 4, 21 бал)

Модель з однаковим числом для трьох типів клітин отримує з блоку 4 рівно нуль.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from scoring import CELLS, calibrate_to_kappa, score_submission, to_submission
from splits import cluster_folds

SEED = 42

# Параметри для СИЛИ: сигнал сильний, можна дати моделі розгорнутись.
PARAMS_M = dict(
    n_estimators=600, learning_rate=0.03, num_leaves=31, max_depth=-1,
    min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.6,
    reg_alpha=0.1, reg_lambda=1.0, random_state=SEED, n_jobs=-1, verbose=-1,
)

# Параметри для ВІДХИЛЕННЯ: сигнал слабкий і шумний. Жорстко тиснемо,
# інакше модель вивчить шум і блок 4 на валідації впаде нижче нуля.
PARAMS_D = dict(
    n_estimators=300, learning_rate=0.02, num_leaves=7, max_depth=3,
    min_child_samples=40, subsample=0.7, subsample_freq=1, colsample_bytree=0.4,
    reg_alpha=1.0, reg_lambda=10.0, random_state=SEED, n_jobs=-1, verbose=-1,
)


def targets_from_train(df: pd.DataFrame) -> pd.DataFrame:
    """Таблиця організатора → log2 по трьох типах клітин (NaN де не вимірювали)."""
    out = pd.DataFrame(index=df.index)
    for cell, cfg in CELLS.items():
        if f"log2_{cell}" in df.columns:
            out[cell] = pd.to_numeric(df[f"log2_{cell}"], errors="coerce")
        else:
            out[cell] = np.log2(pd.to_numeric(df[cfg["col"]], errors="coerce"))
    return out


def decompose(y: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    """y_c → (m, d_c). Середнє береться лише по виміряних типах клітин."""
    m = y.mean(axis=1, skipna=True)
    d = y.sub(m, axis=0)
    return m, d


class IresModel:
    def __init__(self, params_m=None, params_d=None):
        self.params_m = params_m or PARAMS_M
        self.params_d = params_d or PARAMS_D
        self.model_m: LGBMRegressor | None = None
        self.model_d: dict[str, LGBMRegressor] = {}
        self.alpha: dict[str, float] = {c: 1.0 for c in CELLS}
        self.feature_names: list[str] = []

    def fit(self, X: pd.DataFrame, y: pd.DataFrame) -> "IresModel":
        self.feature_names = list(X.columns)
        m, d = decompose(y)

        ok = m.notna()
        self.model_m = LGBMRegressor(**self.params_m).fit(X[ok], m[ok])

        for cell in CELLS:                       # пропуски просто не навчають цю модель
            ok_c = d[cell].notna()
            self.model_d[cell] = LGBMRegressor(**self.params_d).fit(X[ok_c], d[cell][ok_c])
        return self

    def predict_log2(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X[self.feature_names]
        m_hat = self.model_m.predict(X)
        out = pd.DataFrame(
            {c: m_hat + self.model_d[c].predict(X) for c in CELLS}, index=X.index
        )
        return calibrate_to_kappa(out, self.alpha)

    # ------------------------------------------------------------ важливість
    def importance(self, top: int = 25) -> pd.DataFrame:
        imp = pd.DataFrame({"m": self.model_m.feature_importances_}, index=self.feature_names)
        for c, mdl in self.model_d.items():
            imp[f"d_{c}"] = mdl.feature_importances_
        return imp.sort_values("m", ascending=False).head(top)


# --------------------------------------------------------------------- CV
def cross_validate(X: pd.DataFrame, y: pd.DataFrame, groups: pd.Series,
                   n_splits: int = 5, fit_alpha: bool = True, verbose: bool = True):
    """
    GroupKFold по cluster. Повертає out-of-fold прогнози в log2 і підібране alpha.
    Alpha шукається на OOF — тобто на даних, яких моделі не бачили.
    """
    oof = pd.DataFrame(np.nan, index=X.index, columns=list(CELLS))
    folds = cluster_folds(pd.DataFrame(index=X.index).assign(cluster=groups.values),
                          n_splits=n_splits)

    for i, (tr, te) in enumerate(folds, 1):
        mdl = IresModel().fit(X.iloc[tr], y.iloc[tr])
        mdl.alpha = {c: 1.0 for c in CELLS}          # без калібрування всередині фолду
        oof.iloc[te] = mdl.predict_log2(X.iloc[te]).values
        if verbose:
            print(f"    фолд {i}/{n_splits} готовий")

    alpha = {c: 1.0 for c in CELLS}
    if fit_alpha:
        alpha = fit_alpha_on_oof(y, oof)
        if verbose:
            print(f"    підібране alpha: { {k: round(v,2) for k,v in alpha.items()} }")
    return oof, alpha


def fit_alpha_on_oof(y_true: pd.DataFrame, oof_log2: pd.DataFrame,
                     grid=np.arange(0.05, 1.51, 0.025), shared: bool = True) -> dict[str, float]:
    """
    ŷ ← κ_c + α(ŷ − κ_c). Підбір α проти ПОВНОЇ формули скорингу, не лише блоку 3.

    Чому саме так. Раніше тут максимізувався тільки блок 3. Якщо блок 3 дорівнює
    нулю при всіх α (а так буває, коли модель не б'є константний предиктор),
    argmax повертав перший елемент сітки. При сітці від нуля це давало α = 0,
    тобто КОНСТАНТНИЙ прогноз — і блоки 1, 2 та 4 обнулялися разом з ним.
    Тепер цільова функція бачить усі чотири блоки, тож виродження неможливе.

    α спільне для трьох типів клітин: блок 4 рахує Spearman різниці y_a − y_b,
    і при спільному α вона перетворюється афінно (Δ̂ = (κ_a−κ_b)(1−α) + αΔ),
    тобто ранги різниць зберігаються точно. При різних α порядок перемішується.
    """
    from scoring import score_submission, to_submission

    truth = pd.DataFrame({cfg["col"]: np.power(2.0, y_true[c]) for c, cfg in CELLS.items()},
                         index=y_true.index)

    def total(alpha: dict[str, float]) -> float:
        pred = calibrate_to_kappa(oof_log2, alpha)
        try:
            return score_submission(truth, to_submission(pred), verbose=False)["total_automatic"]
        except Exception:
            return -np.inf

    if shared:
        scores = [(total({c: float(a) for c in CELLS}), float(a)) for a in grid]
        best = max(scores)[0]
        # серед рівних беремо α, найближче до 1.0: менше спотворює прогноз
        cands = [a for sc, a in scores if sc >= best - 1e-9]
        a_best = min(cands, key=lambda a: abs(a - 1.0))
        return {c: a_best for c in CELLS}

    # покроково по клітинах, із тим самим критерієм повного скору
    alpha = {c: 1.0 for c in CELLS}
    for cell in CELLS:
        scores = []
        for a in grid:
            trial = dict(alpha); trial[cell] = float(a)
            scores.append((total(trial), float(a)))
        best = max(scores)[0]
        cands = [a for sc, a in scores if sc >= best - 1e-9]
        alpha[cell] = min(cands, key=lambda a: abs(a - 1.0))
    return alpha


def report_cv(y_true: pd.DataFrame, oof_log2: pd.DataFrame, alpha=None, verbose=True) -> dict:
    """Друкує бали по блоках так само, як рахуватиме організатор."""
    pred = calibrate_to_kappa(oof_log2, alpha) if alpha else oof_log2
    truth = pd.DataFrame(
        {cfg["col"]: np.power(2.0, y_true[c]) for c, cfg in CELLS.items()}, index=y_true.index
    )
    return score_submission(truth, to_submission(pred), verbose=verbose)
