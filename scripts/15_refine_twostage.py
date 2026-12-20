#!/usr/bin/env python3
"""
Крок 15. Уточнення надбудови: дрібніша сітка ваг і змішані режими.

Навіщо. Крок 9 шукав ваги по сітці {0, 0.4, 0.8, 1.2, 1.6} і знайшов оптимум
рівно в НАЙМЕНШОМУ ненульовому вузлі — w_clf = w_reg = 0.4. Це ознака того,
що справжній максимум лежить лівіше 0.4 або між 0.4 і 0.8, а сітка з кроком
0.4 його просто не бачить.

Друге. Режим був бінарний: або обидві добавки спільні (блок 4 цілий, блоки 1-3
ростуть мало), або обидві по-клітинні (блоки 1-3 ростуть, блок 4 платить -0.63).
Змішані варіанти не пробували взагалі.

OOF базової моделі та спеціалістів рахуються ОДИН раз і лягають у кеш, бо
саме вони довгі; сам перебір сітки після цього миттєвий.

УВАГА щодо чесності числа. Сітка підбирається проти тієї самої OOF-оцінки, яку
ми потім і доповідаємо, тому дрібніша сітка = більший ризик підгонки під спліт.
Приріст у третьому знаку тут не означає нічого; довіряти варто лише помітному.
"""
import argparse, json, os, pickle, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pandas as pd

import discriminator
import twostage
from features import load_table
from model import cross_validate, report_cv, targets_from_train
from paths import find_train, sniff_sep
from scoring import CELLS, calibrate_to_kappa, score_submission, to_submission

CACHE = "data/processed/twostage_oof.pkl"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", default=None)
    p.add_argument("--features", default="data/processed/features_train.csv.gz")
    p.add_argument("--negatives", default="data/interim/negatives.csv")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--neg-jobs", type=int, default=4)
    p.add_argument("--step", type=float, default=0.1, help="крок сітки ваг")
    p.add_argument("--wmax", type=float, default=1.6)
    p.add_argument("--refresh", action="store_true", help="перерахувати OOF, не брати кеш")
    a = p.parse_args()

    src = find_train(a.train)
    df = pd.read_csv(src, sep=sniff_sep(src)).set_index("guid")
    y = targets_from_train(df)
    groups = df["cluster"]

    if os.path.exists(CACHE) and not a.refresh:
        print(f"OOF з кешу {CACHE}")
        base, P, G = pickle.load(open(CACHE, "rb"))
    else:
        X = load_table(a.features).reindex(df.index)
        if a.negatives and os.path.exists(a.negatives):
            neg = pd.read_csv(a.negatives).set_index("guid")
            Xn = discriminator.negatives_features(neg, jobs=a.neg_jobs)
            Xn = Xn.reindex(columns=X.columns.intersection(Xn.columns))
            sc, _ = discriminator.fit_discriminator(X[Xn.columns], Xn, groups,
                                                    neg.get("source_guid"),
                                                    n_splits=a.folds, verbose=False)
            X = discriminator.add_feature(X, sc)
        print("базова модель…", flush=True)
        base, _ = cross_validate(X, y, groups, n_splits=a.folds, fit_alpha=False,
                                 verbose=False)
        print("спеціалісти…", flush=True)
        P, G = twostage.oof_specialists(X, y, groups, n_splits=a.folds)
        os.makedirs(os.path.dirname(CACHE), exist_ok=True)
        pickle.dump((base, P, G), open(CACHE, "wb"))
        print(f"OOF збережено в кеш {CACHE}")

    zstats = twostage.zstats_from_oof(P, G)
    truth = pd.DataFrame({cfg["col"]: np.power(2.0, y[c]) for c, cfg in CELLS.items()},
                         index=y.index)
    ALPHA_GRID = np.arange(0.05, 1.45, 0.05)

    def total(mix, alpha):
        try:
            return score_submission(truth, to_submission(calibrate_to_kappa(mix, alpha)),
                                    verbose=False)["total_automatic"]
        except Exception:
            return -np.inf

    def best_alpha(mix):
        scores = [(total(mix, {c: float(al) for c in CELLS}), float(al)) for al in ALPHA_GRID]
        top = max(scores)[0]
        al = min([v for s, v in scores if s >= top - 1e-9], key=lambda v: abs(v - 1.0))
        return {c: al for c in CELLS}, top

    a0, s0 = best_alpha(base)
    print(f"\nбаза без надбудови: {s0:.2f}/75")

    W = np.round(np.arange(0.0, a.wmax + 1e-9, a.step), 3)
    print(f"сітка ваг: {len(W)} вузлів від 0 до {a.wmax} з кроком {a.step}")
    print(f"режими: {list(twostage.MODES)}\n")

    best = {"mode": None, "w_clf": 0.0, "w_reg": 0.0, "score": s0, "alpha": a0}
    per_mode = {}
    for mode in twostage.MODES:
        loc = {"score": -np.inf}
        for w1 in W:
            for w2 in W:
                if w1 == 0 and w2 == 0:
                    continue
                mix = twostage.mix(base, P, G, mode, float(w1), float(w2), zstats)
                al, sc = best_alpha(mix)
                if sc > loc["score"]:
                    loc = {"mode": mode, "w_clf": float(w1), "w_reg": float(w2),
                           "score": sc, "alpha": al}
        per_mode[mode] = loc
        print(f"  {mode:11s} найкраще {loc['score']:.2f}  "
              f"w_clf={loc['w_clf']:.2f} w_reg={loc['w_reg']:.2f} "
              f"alpha={list(loc['alpha'].values())[0]:.2f}", flush=True)
        if loc["score"] > best["score"]:
            best = loc

    if best["mode"] is None:
        print("\nприросту немає")
        return

    print(f"\nПЕРЕМОЖЕЦЬ: режим={best['mode']} w_clf={best['w_clf']:.2f} "
          f"w_reg={best['w_reg']:.2f} alpha={list(best['alpha'].values())[0]:.2f}")
    print()
    r = report_cv(y, twostage.mix(base, P, G, best["mode"], best["w_clf"], best["w_reg"],
                                  zstats), best["alpha"])
    print(f"\nпроти бази: {r['total_automatic'] - s0:+.2f}")

    os.makedirs("reports", exist_ok=True)
    json.dump({"best": {k: v for k, v in best.items() if k != "alpha"},
               "alpha": best["alpha"],
               "per_mode": {m: {k: v for k, v in d.items() if k != "alpha"}
                            for m, d in per_mode.items()},
               "base": s0, "step": a.step},
              open("reports/twostage_refined.json", "w"), indent=2)
    print("збережено: reports/twostage_refined.json")


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()
