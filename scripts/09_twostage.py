#!/usr/bin/env python3
"""
Крок 9. Двоступенева надбудова — без жодної мовної моделі.

Блоки 2 і 3 рахуються ТІЛЬКИ на справжніх активних, а базова модель навчена на
всьому наборі, де активних 12-56 %. Тому тут додаються два спеціалісти:

  p_c  — класифікатор active/inactive            (працює на блок 1)
  g_c  — регресор, навчений ТІЛЬКИ на активних   (працює на блоки 2 і 3)

Два режими додавання поправки:
  shared  — ОДНАКОВА добавка до всіх трьох клітин. Різниця y_a - y_b не
            змінюється взагалі, тож блок 4 зберігається точно.
  percell — своя добавка на кожну клітину: гнучкіше для блоків 1-3,
            але спотворює різниці й зазвичай коштує блоку 4.

Ваги й режим шукаються проти самої формули скорингу. Якщо приросту немає —
скрипт так і каже й нічого не змінює.
"""
import argparse, json, os, pickle, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pandas as pd

import discriminator
import twostage
from features import build_table, load_table
from model import cross_validate, report_cv, targets_from_train
from paths import find_train, sniff_sep
from scoring import CELLS, calibrate_to_kappa, score_submission, to_submission
from twostage import P_CLF, P_REG, SEED

ALPHA_GRID = np.arange(0.1, 1.45, 0.1)
W_GRID = np.arange(0.0, 1.61, 0.4)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", default=None)
    p.add_argument("--features", default="data/processed/features_train.csv.gz")
    p.add_argument("--negatives", default="data/interim/negatives.csv")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--jobs", type=int, default=max(os.cpu_count() - 1, 1))
    p.add_argument("--neg-jobs", type=int, default=4)
    p.add_argument("--model", default="models/ires_model.pkl",
                   help="бандл, у який покласти знайдену надбудову")
    a = p.parse_args()

    src = find_train(a.train)
    df = pd.read_csv(src, sep=sniff_sep(src)).set_index("guid")
    X = load_table(a.features).reindex(df.index)
    y = targets_from_train(df)
    groups = df["cluster"]

    if a.negatives and os.path.exists(a.negatives):
        neg = pd.read_csv(a.negatives).set_index("guid")
        Xn = discriminator.negatives_features(neg, jobs=a.neg_jobs)
        Xn = Xn.reindex(columns=X.columns.intersection(Xn.columns))
        sc, _ = discriminator.fit_discriminator(X[Xn.columns], Xn, groups,
                                                neg.get("source_guid"),
                                                n_splits=a.folds, verbose=False)
        X = discriminator.add_feature(X, sc)

    truth = pd.DataFrame({cfg["col"]: np.power(2.0, y[c]) for c, cfg in CELLS.items()},
                         index=y.index)

    def total(mix, alpha):
        try:
            return score_submission(truth, to_submission(calibrate_to_kappa(mix, alpha)),
                                    verbose=False)["total_automatic"]
        except Exception:
            return -np.inf

    def best_alpha(mix):
        """Спільне α, підібране проти ПОВНОЇ формули. Серед рівних — найближче до 1."""
        scores = [(total(mix, {c: float(al) for c in CELLS}), float(al)) for al in ALPHA_GRID]
        top = max(scores)[0]
        al = min([v for s, v in scores if s >= top - 1e-9], key=lambda v: abs(v - 1.0))
        return {c: al for c in CELLS}, top

    print("базова модель…", flush=True)
    base, _ = cross_validate(X, y, groups, n_splits=a.folds, fit_alpha=False, verbose=False)
    a0, s0 = best_alpha(base)
    print("\nБАЗА:")
    r_base = report_cv(y, base, a0)

    print("\nспеціалісти…", flush=True)
    P, G = twostage.oof_specialists(X, y, groups, n_splits=a.folds)
    zstats = twostage.zstats_from_oof(P, G)

    # Той самий mix(), яким потім рахує 03_predict.py: вимір і подача — один код.
    build = {
        mode: (lambda w1, w2, _m=mode: twostage.mix(base, P, G, _m, w1, w2, zstats))
        for mode in ("shared", "percell")
    }

    print("\nпошук режиму і ваг проти формули скорингу…", flush=True)
    best = {"mode": None, "w1": 0.0, "w2": 0.0, "score": s0, "alpha": a0}
    for mode, fn in build.items():
        for w1 in W_GRID:
            for w2 in W_GRID:
                if w1 == 0 and w2 == 0:
                    continue
                mix = fn(float(w1), float(w2))
                al, sc = best_alpha(mix)
                if sc > best["score"]:
                    best = {"mode": mode, "w1": float(w1), "w2": float(w2),
                            "score": sc, "alpha": al}
        print(f"  після режиму {mode}: найкраще {best['score']:.2f} ({best['mode']})", flush=True)

    if best["mode"] is None:
        print("\nприросту немає — лишайте базову модель, нічого не міняйте")
        return

    print(f"\nнайкраще: режим={best['mode']}  w_класифікатор={best['w1']:.1f}  "
          f"w_регресор={best['w2']:.1f}  alpha={list(best['alpha'].values())[0]:.2f}")
    print("\nЗ НАДБУДОВОЮ:")
    r_new = report_cv(y, build[best["mode"]](best["w1"], best["w2"]), best["alpha"])
    print(f"\nприріст: {r_new['total_automatic'] - r_base['total_automatic']:+.2f} бала")

    os.makedirs("reports", exist_ok=True)
    json.dump({"mode": best["mode"], "w_clf": best["w1"], "w_reg": best["w2"],
               "alpha": best["alpha"], "base": r_base["total_automatic"],
               "new": r_new["total_automatic"]},
              open("reports/twostage.json", "w"), indent=2)
    print("збережено: reports/twostage.json")

    # --- у бандл, інакше 03_predict.py надбудову не застосує (контракт із CLAUDE.md)
    if not os.path.exists(a.model):
        print(f"\n{a.model} немає — спершу прожени 02_train_cv.py, надбудову нікуди класти")
        return
    print("\nфінальні спеціалісти на всіх даних…", flush=True)
    spec = twostage.fit_final(X, y)
    bundle = pickle.load(open(a.model, "rb"))
    if not isinstance(bundle, dict):
        bundle = {"model": bundle, "aux_model": None, "lm": None}
    bundle["twostage"] = {
        "mode": best["mode"], "w_clf": best["w1"], "w_reg": best["w2"],
        "alpha": best["alpha"], "specialists": spec, "zstats": zstats,
        "features": list(X.columns),
        "oof_total": float(r_new["total_automatic"]),
    }
    pickle.dump(bundle, open(a.model, "wb"))
    print(f"надбудова покладена в {a.model} під ключем 'twostage' "
          f"(ключі: {sorted(bundle)})")


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()
