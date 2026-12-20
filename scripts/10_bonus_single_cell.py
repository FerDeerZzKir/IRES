#!/usr/bin/env python3
"""
Крок 10. БОНУС: модель-спеціаліст на ОДНОМУ типі клітин (до 9 додаткових балів).

Умова: «Build a specialized model to predict the activity in an organizer-specified
single cell type only. The model training set should include only the MPRA data for
specified cell type. Metrics the same except Cell-type discrimination (up to 3 extra
points each)» — тобто блоки 1, 2 і 3 по 3 бали.

Це майже безкоштовно: той самий пайплайн, тільки навчання на одній колонці.

    python scripts/10_bonus_single_cell.py --cell tcell
"""
import argparse, json, os, pickle, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.model_selection import GroupKFold

import discriminator
from features import build_table, load_table
from model import PARAMS_M, targets_from_train
from paths import find_train, sniff_sep
from scoring import CELLS, R_LO, to_submission
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score


def score_single(y_true, y_pred, cfg):
    """Блоки 1-3 для одного типу клітин, по 3 бали кожен (бонусна шкала)."""
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    yt, yp = np.asarray(y_true)[m], np.asarray(y_pred)[m]
    act = (yt > 0).astype(int)
    pi = act.mean()
    clip01 = lambda x: float(min(max(x, 0.0), 1.0))

    b1 = 3 * clip01((average_precision_score(act, yp) - pi) / (1 - pi)) if 0 < pi < 1 else 0.0
    A = yt > 0
    b2 = (3 * clip01(spearmanr(yt[A], yp[A]).statistic)
          if A.sum() >= 3 and np.ptp(yp[A]) > 0 else 0.0)   # константний прогноз: rho не визначена
    rmse = float(np.sqrt(np.mean((yt[A] - yp[A]) ** 2))) if A.sum() else np.nan
    b3 = 3 * clip01((cfg["R_hi"] - rmse) / (cfg["R_hi"] - R_LO)) if np.isfinite(rmse) else 0.0
    return {"block1": round(b1, 3), "block2": round(b2, 3), "block3": round(b3, 3),
            "total": round(b1 + b2 + b3, 3), "pi": round(pi, 4), "rmse": round(rmse, 4),
            "n": int(m.sum())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cell", required=True, choices=list(CELLS))
    p.add_argument("--train", default=None)
    p.add_argument("--features", default="data/processed/features_train.csv.gz")
    p.add_argument("--negatives", default="data/interim/negatives.csv")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--jobs", type=int, default=max(os.cpu_count() - 1, 1))
    p.add_argument("--neg-jobs", type=int, default=4)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    cell, cfg = a.cell, CELLS[a.cell]
    out = a.out or f"models/bonus_{cell}.pkl"

    src = find_train(a.train)
    df = pd.read_csv(src, sep=sniff_sep(src)).set_index("guid")
    X = load_table(a.features).reindex(df.index)
    y = targets_from_train(df)[cell]
    groups = df["cluster"]

    if a.negatives and os.path.exists(a.negatives):
        neg = pd.read_csv(a.negatives).set_index("guid")
        Xn = discriminator.negatives_features(neg, jobs=a.neg_jobs)
        Xn = Xn.reindex(columns=X.columns.intersection(Xn.columns))
        sc, aux_model = discriminator.fit_discriminator(X[Xn.columns], Xn, groups,
                                              neg.get("source_guid"), n_splits=a.folds, verbose=False)
        X = discriminator.add_feature(X, sc)
    else:
        aux_model = None

    ok = y.notna()
    X, y, groups = X[ok], y[ok], groups[ok]
    print(f"{cell}: {len(y)} вимірювань, активних {int((y>0).sum())} ({(y>0).mean()*100:.1f} %)")

    oof = pd.Series(np.nan, index=y.index)
    for tr, te in GroupKFold(n_splits=a.folds).split(X, groups=groups):
        oof.iloc[te] = LGBMRegressor(**PARAMS_M).fit(X.iloc[tr], y.iloc[tr]).predict(X.iloc[te])

    # те саме стиснення до kappa: блок 3 єдиний, кого воно стосується, ранги не чіпає
    best = (1.0, -np.inf, None)
    for alpha in np.arange(0.0, 1.51, 0.025):
        cal = cfg["kappa"] + alpha * (oof - cfg["kappa"])
        s = score_single(y, cal, cfg)
        if s["total"] > best[1]:
            best = (float(alpha), s["total"], s)
    alpha, _, s = best

    print(f"\nБОНУС ({cell}), out-of-fold, alpha={alpha:.3f}")
    print(f"  блок 1  AUPRC     {s['block1']:5.2f} / 3")
    print(f"  блок 2  Spearman  {s['block2']:5.2f} / 3")
    print(f"  блок 3  RMSE      {s['block3']:5.2f} / 3   (RMSE {s['rmse']} проти стелі {cfg['R_hi']})")
    print(f"  РАЗОМ             {s['total']:5.2f} / 9")

    final = LGBMRegressor(**PARAMS_M).fit(X, y)
    os.makedirs("models", exist_ok=True)
    pickle.dump({"model": final, "cell": cell, "alpha": alpha, "aux_model": aux_model,
                 "features": list(X.columns)}, open(out, "wb"))
    json.dump({"cell": cell, "alpha": alpha, **s},
              open(f"reports/bonus_{cell}.json", "w"), indent=2)
    print(f"\nзбережено: {out}   звіт: reports/bonus_{cell}.json")


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()
