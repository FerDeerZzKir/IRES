"""
Двоступенева надбудова: спільний код для кроку 9 (вимір) і кроку 3 (сабміт).

Навіщо окремий модуль. Раніше 09_twostage.py рахував приріст у себе всередині
і зберігав лише звіт, а 03_predict.py про надбудову не знав — виміряні +1.59
бала в сабміт не потрапляли. Тепер обидва шляхи йдуть через mix() тут, тож
число, яке надрукував крок 9, і число, яке піде в подачу, рахує один код.

Що кладеться в бандл під ключем "twostage":
    mode, w_clf, w_reg, alpha  — знайдені кроком 9 проти формули скорингу
    specialists                — класифікатор і регресор-на-активних на КОЖЕН тип клітин,
                                 довчені на ВСІХ даних (не з останнього фолду)
    zstats                     — середнє й σ out-of-fold розподілів P і G
    features                   — порядок колонок, на якому спеціалісти навчені

Про zstats. Ваги w_clf і w_reg підібрані на z-оцінках OOF-прогнозів, тому на
нових даних нормувати треба ТИМИ Ж статистиками, інакше величина поправки
поїде, а разом із нею й підібрані ваги. Зберігаємо їх явно.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor

from scoring import CELLS, calibrate_to_kappa

SEED = 42
P_CLF = dict(n_estimators=500, learning_rate=0.04, num_leaves=31, min_child_samples=20,
             subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=1.0,
             random_state=SEED, n_jobs=-1, verbose=-1)
P_REG = dict(n_estimators=500, learning_rate=0.02, num_leaves=15, max_depth=4,
             min_child_samples=15, subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
             reg_lambda=5.0, random_state=SEED, n_jobs=-1, verbose=-1)


def zstats_from_oof(P: pd.DataFrame, G: pd.DataFrame) -> dict:
    """Середнє й σ по кожній колонці OOF — та сама нормування, що в кроці 9."""
    return {
        "P": {c: (float(np.nanmean(P[c])), float(np.nanstd(P[c]))) for c in CELLS},
        "G": {c: (float(np.nanmean(G[c])), float(np.nanstd(G[c]))) for c in CELLS},
    }


def _zapply(df: pd.DataFrame, stats: dict) -> pd.DataFrame:
    out = {}
    for c in CELLS:
        m, s = stats[c]
        out[c] = (np.asarray(df[c], float) - m) / (s if s > 1e-9 else 1.0)
    return pd.DataFrame(out, index=df.index).fillna(0.0)


# Чи йде добавка по-клітинно: (класифікатор, регресор).
# Спільна добавка не чіпає різниці y_a - y_b, тож блок 4 зберігається точно;
# по-клітинна гнучкіша для блоків 1-3, але блок 4 за неї платить.
MODES = {
    "shared":     (False, False),
    "percell":    (True, True),
    "clf_shared": (False, True),    # класифікатор спільно, регресор по клітинах
    "reg_shared": (True, False),    # навпаки
}


def _spread(Z: pd.DataFrame, per_cell: bool, index) -> pd.DataFrame:
    if per_cell:
        return Z
    s = Z.mean(axis=1)
    return pd.DataFrame({c: s for c in CELLS}, index=index)


def mix(base: pd.DataFrame, P: pd.DataFrame, G: pd.DataFrame, mode: str,
        w_clf: float, w_reg: float, zstats: dict) -> pd.DataFrame:
    """base — прогноз базової моделі в log2. Повертає суміш БЕЗ калібрування."""
    Pz, Gz = _zapply(P, zstats["P"]), _zapply(G, zstats["G"])
    pc_clf, pc_reg = MODES[mode]
    return (base
            .add(_spread(Pz, pc_clf, base.index) * w_clf)
            .add(_spread(Gz, pc_reg, base.index) * w_reg))


def oof_specialists(X: pd.DataFrame, y: pd.DataFrame, groups, n_splits: int = 5,
                    verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Out-of-fold спеціалісти. GroupKFold по cluster — інакше витік."""
    from sklearn.model_selection import GroupKFold
    folds = list(GroupKFold(n_splits=n_splits).split(X, groups=np.asarray(groups)))
    P = pd.DataFrame(np.nan, index=X.index, columns=list(CELLS))
    G = pd.DataFrame(np.nan, index=X.index, columns=list(CELLS))
    for cell in CELLS:
        yc = y[cell]
        for tr, te in folds:
            m_tr = yc.iloc[tr].notna()
            lab = (yc.iloc[tr][m_tr] > 0).astype(int)
            if lab.nunique() == 2 and m_tr.sum() >= 30:
                clf = LGBMClassifier(**P_CLF).fit(X.iloc[tr][m_tr.to_numpy()], lab)
                p = np.clip(clf.predict_proba(X.iloc[te])[:, 1], 1e-6, 1 - 1e-6)
                P.iloc[te, P.columns.get_loc(cell)] = np.log(p / (1 - p))
            act = (m_tr & (yc.iloc[tr] > 0)).to_numpy()
            if act.sum() >= 30:
                reg = LGBMRegressor(**P_REG).fit(X.iloc[tr][act], yc.iloc[tr][act])
                G.iloc[te, G.columns.get_loc(cell)] = reg.predict(X.iloc[te])
        if verbose:
            print(f"  {cell}: класифікатор і регресор-на-активних готові", flush=True)
    return P, G


def fit_final(X: pd.DataFrame, y: pd.DataFrame, verbose: bool = True) -> dict:
    """Спеціалісти на ВСІХ даних. Пропуск у log2_* не бере участі у своїй моделі."""
    spec = {}
    for cell in CELLS:
        yc = y[cell]
        m = yc.notna()
        lab = (yc[m] > 0).astype(int)
        clf = reg = None
        if lab.nunique() == 2 and int(m.sum()) >= 30:
            clf = LGBMClassifier(**P_CLF).fit(X[m.to_numpy()], lab)
        act = (m & (yc > 0)).to_numpy()
        if int(act.sum()) >= 30:
            reg = LGBMRegressor(**P_REG).fit(X[act], yc[act])
        spec[cell] = {"clf": clf, "reg": reg}
        if verbose:
            print(f"  {cell}: фінальні класифікатор{'' if clf is not None else ' (пропущено)'}"
                  f" і регресор{'' if reg is not None else ' (пропущено)'} на всіх даних",
                  flush=True)
    return spec


def predict_pg(spec: dict, X: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Сирі логіти класифікатора і прогнози регресора-на-активних."""
    P = pd.DataFrame(np.nan, index=X.index, columns=list(CELLS))
    G = pd.DataFrame(np.nan, index=X.index, columns=list(CELLS))
    for cell in CELLS:
        s = spec[cell]
        if s["clf"] is not None:
            p = np.clip(s["clf"].predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
            P[cell] = np.log(p / (1 - p))
        if s["reg"] is not None:
            G[cell] = s["reg"].predict(X)
    return P, G


def apply_state(state: dict, X: pd.DataFrame, base_log2: pd.DataFrame) -> pd.DataFrame:
    """Шлях сабміту: спеціалісти → суміш → калібрування κ + α(ŷ − κ)."""
    Xs = X.reindex(columns=state["features"], fill_value=0.0)
    P, G = predict_pg(state["specialists"], Xs)
    m = mix(base_log2, P, G, state["mode"], state["w_clf"], state["w_reg"], state["zstats"])
    return calibrate_to_kappa(m, state["alpha"])
