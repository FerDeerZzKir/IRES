"""
Допоміжний дискримінатор «схоже на справжній елемент / перемішана послідовність».

Навіщо. Негативи не мають виміряної активності, тож додавати їх прямо в регресію
не можна — це зіпсує блоки 2 і 3 вигаданими значеннями. Натомість навчаємо
ОКРЕМИЙ бінарний класифікатор (реальні послідовності проти перемішаних) і
додаємо його скор як ОДНУ ознаку. Регресія лишається чистою, а блок 1 отримує
сигнал про те, чи взагалі ця послідовність схожа на функціональний елемент.

Скор для тренувальних рядків рахується ТІЛЬКИ out-of-fold, інакше це витік.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.model_selection import GroupKFold

PARAMS = dict(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=20,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=1.0,
              random_state=42, n_jobs=-1, verbose=-1)
COL = "neg_discriminator"


def fit_discriminator(X_pos: pd.DataFrame, X_neg: pd.DataFrame, groups_pos,
                      neg_source_guid=None, n_splits=5, verbose=True):
    """
    Повертає (oof_scores для X_pos, модель навчена на всьому).
    Негатив успадковує групу своєї батьківської послідовності — інакше перемішаний
    варіант послідовності з train потрапляє у валідацію до неї самої.
    """
    g_pos = pd.Series(np.asarray(groups_pos), index=X_pos.index).astype(str)
    if neg_source_guid is not None:
        g_neg = pd.Series(neg_source_guid, index=X_neg.index).map(g_pos).astype(str)
        g_neg = g_neg.fillna(pd.Series(X_neg.index, index=X_neg.index).astype(str))
    else:
        g_neg = pd.Series(X_neg.index, index=X_neg.index).astype(str)

    X = pd.concat([X_pos, X_neg]); y = np.r_[np.ones(len(X_pos)), np.zeros(len(X_neg))]
    g = pd.concat([g_pos, g_neg]).to_numpy()

    oof = np.full(len(X), np.nan)
    for tr, te in GroupKFold(n_splits=n_splits).split(X, groups=g):
        m = LGBMClassifier(**PARAMS).fit(X.iloc[tr], y[tr])
        oof[te] = m.predict_proba(X.iloc[te])[:, 1]
    if verbose:
        from sklearn.metrics import roc_auc_score
        ok = np.isfinite(oof)
        print(f"  дискримінатор реальні/перемішані: AUC = {roc_auc_score(y[ok], oof[ok]):.3f}")
        print("  (близько 0.5 — негативи надто важкі або ознаки сліпі; "
              "близько 1.0 — негативи надто легкі)")
    full = LGBMClassifier(**PARAMS).fit(X, y)
    return pd.Series(oof[:len(X_pos)], index=X_pos.index, name=COL), full


def add_feature(X: pd.DataFrame, scores: pd.Series) -> pd.DataFrame:
    out = X.copy()
    out[COL] = scores.reindex(X.index).astype("float32")
    return out


def apply_discriminator(X: pd.DataFrame, model) -> pd.DataFrame:
    out = X.copy()
    out[COL] = model.predict_proba(X[model.feature_name_])[:, 1].astype("float32")
    return out


def negatives_features(neg, cache="data/processed/features_negatives.csv.gz", jobs=4):
    """
    Ознаки для негативів з кешем. Без нього кожен скрипт рахує ті самі 1686
    згортань наново, а паралельні процеси з матрицями bpp з'їдають пам'ять.
    """
    import os
    from features import build_table, load_table, save_table
    if cache and os.path.exists(cache):
        try:
            cached = load_table(cache)
            if set(cached.index) == set(neg.index):
                print(f"  ознаки негативів з кешу {cache}")
                return cached.reindex(neg.index)
        except Exception:
            pass
    print(f"  рахую ознаки негативів у {jobs} потоки (разово, далі з кешу)")
    Xn = build_table(neg["sequence"].tolist(), neg.index.tolist(), n_jobs=jobs)
    if cache:
        save_table(Xn, cache)
        print(f"  збережено в кеш: {cache}")
    return Xn
