#!/usr/bin/env python3
"""
Крок 2. Крос-валідація з друком балів по блоках + фінальна модель.

Опційні надбудови:
  --negatives data/interim/negatives.csv   допоміжний дискримінатор як ознака
  --lm-embeddings <csv.gz>                 заморожені ембединги мовної моделі
  --sanity                                 три перевірки на самообман
"""
import argparse, json, os, pickle, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pandas as pd

import discriminator
from features import build_table, load_table
from model import IresModel, cross_validate, report_cv, targets_from_train
from paths import find_train, sniff_sep
from sanity import run_all

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", default=None)
    p.add_argument("--features", default="data/processed/features_train.csv.gz")
    p.add_argument("--negatives", default=None)
    p.add_argument("--neg-features", default="data/processed/features_negatives.csv.gz",
                   help="кеш ознак негативів: рахується раз, далі читається з диска")
    p.add_argument("--neg-jobs", type=int, default=4,
                   help="процесів на рахунок негативів; ViennaRNA їсть пам'ять, 13 забагато")
    p.add_argument("--lm-embeddings", default=None)
    p.add_argument("--extra-features", default=None,
                   help="ще одна таблиця ознак з індексом guid (напр. IRES-LM)")
    p.add_argument("--model-out", default="models/ires_model.pkl")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--jobs", type=int, default=max(os.cpu_count() - 1, 1))
    p.add_argument("--sanity", action="store_true")
    a = p.parse_args()

    train_path = find_train(a.train)
    print(f"читаю: {train_path}")
    df = pd.read_csv(train_path, sep=sniff_sep(train_path)).set_index("guid")
    X = load_table(a.features).reindex(df.index)
    y = targets_from_train(df)
    groups = df["cluster"] if "cluster" in df.columns else pd.Series(range(len(df)), index=df.index)

    bundle = {"aux_model": None, "lm": None}

    if a.lm_embeddings and os.path.exists(a.lm_embeddings):
        E = load_table(a.lm_embeddings).reindex(df.index)
        X = pd.concat([X, E], axis=1)
        print(f"ембединги мовної моделі: +{E.shape[1]} колонок")
        if os.path.exists("models/lm_embed.pkl"):
            bundle["lm"] = pickle.load(open("models/lm_embed.pkl", "rb"))

    if a.extra_features and os.path.exists(a.extra_features):
        F = load_table(a.extra_features).reindex(df.index)
        n_nan = int(F.isna().all(axis=1).sum())
        X = pd.concat([X, F], axis=1)
        print(f"додаткові ознаки: +{F.shape[1]} колонок" +
              (f"   УВАГА: {n_nan} рядків без значень — перевір guid" if n_nan else ""))

    if a.negatives and os.path.exists(a.negatives):
        neg = pd.read_csv(a.negatives).set_index("guid")
        print(f"\nдопоміжний дискримінатор на {len(neg)} негативах")
        # кеш: без нього кожен прогін рахує ті самі 1686 згортань наново,
        # а 13 паралельних процесів із матрицями bpp з'їдають усю пам'ять
        Xn = None
        if a.neg_features and os.path.exists(a.neg_features):
            try:
                cached = load_table(a.neg_features)
                if set(cached.index) == set(neg.index):
                    Xn = cached.reindex(neg.index)
                    print(f"  ознаки негативів узято з кешу {a.neg_features}")
                else:
                    print("  кеш не відповідає поточним негативам — рахую наново")
            except Exception as e:
                print(f"  кеш не прочитався ({type(e).__name__}) — рахую наново")
        if Xn is None:
            print(f"  рахую ознаки негативів у {a.neg_jobs} потоки (разово, далі з кешу)")
            Xn = build_table(neg["sequence"].tolist(), neg.index.tolist(), n_jobs=a.neg_jobs)
            from features import save_table
            save_table(Xn, a.neg_features)
            print(f"  збережено в кеш: {a.neg_features}")
        Xn = Xn.reindex(columns=X.columns.intersection(Xn.columns))
        Xp = X[Xn.columns]
        scores, aux_model = discriminator.fit_discriminator(Xp, Xn, groups, neg.get("source_guid"),
                                                  n_splits=a.folds)
        X = discriminator.add_feature(X, scores)
        bundle["aux_model"] = aux_model

    print(f"\nпослідовностей: {len(X)}   ознак: {X.shape[1]}   кластерів: {groups.nunique()}")
    print("виміряно: " + ", ".join(f"{c}={int(y[c].notna().sum())}" for c in y.columns))

    print("\nКРОС-ВАЛІДАЦІЯ (GroupKFold по cluster)")
    oof, alpha = cross_validate(X, y, groups, n_splits=a.folds)

    print("\nБЕЗ калібрування:")
    r0 = report_cv(y, oof)
    print("\nЗ калібруванням (ранги не змінюються, блок 3 росте):")
    r1 = report_cv(y, oof, alpha)

    print("\nНАВЧАННЯ ФІНАЛЬНОЇ МОДЕЛІ НА ВСІХ ДАНИХ")
    final = IresModel().fit(X, y); final.alpha = alpha
    bundle["model"] = final
    os.makedirs(os.path.dirname(a.model_out), exist_ok=True)
    pickle.dump(bundle, open(a.model_out, "wb"))
    os.makedirs("models", exist_ok=True)
    oof.to_csv("models/oof_lgbm.csv")
    print(f"збережено: {a.model_out}   OOF: models/oof_lgbm.csv")

    os.makedirs("reports", exist_ok=True)
    json.dump({"cv_raw": r0, "cv_calibrated": r1, "alpha": alpha, "n_features": int(X.shape[1])},
              open("reports/cv_report.json", "w"), ensure_ascii=False, indent=2)
    final.importance(25).to_csv("reports/feature_importance.csv")
    print("звіт: reports/cv_report.json   важливість: reports/feature_importance.csv")

    if a.sanity:
        run_all(X, y, groups)


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()   # потрібне на Windows
    main()
