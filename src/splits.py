"""Спліти. Випадковий спліт протікає через кластери ідентичності — не використовувати."""
from __future__ import annotations
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold


def cluster_folds(df: pd.DataFrame, n_splits: int = 5, group_col: str = "cluster"):
    """Основна валідація: жоден кластер не потрапляє і в train, і в test."""
    gkf = GroupKFold(n_splits=n_splits)
    return list(gkf.split(df, groups=df[group_col]))


def family_holdout(df: pd.DataFrame, family_col: str = "family", min_size: int = 20):
    """
    Песимістичний спліт: ціла родина вірусів виноситься в тест.
    Саме він оцінює те, що станеться на IMG/VR (некультивовані віруси, яких не бачили).
    Різниця між cluster_folds і family_holdout — ваша оцінка зсуву домену.
    """
    counts = df[family_col].value_counts()
    for fam in counts[counts >= min_size].index:
        te = np.where(df[family_col].to_numpy() == fam)[0]
        tr = np.where(df[family_col].to_numpy() != fam)[0]
        yield fam, tr, te
