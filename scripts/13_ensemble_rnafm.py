#!/usr/bin/env python3
"""
Крок 13. Злиття бустингу й довченої RNA-FM. Вага шукається проти формули скорингу.

    python scripts/13_ensemble_rnafm.py

Потрібні два файли OOF, обидва порахованi на ТИХ САМИХ фолдах:
    models/oof_lgbm.csv        (крок 02)
    models/lm_rnafm/oof_lm.csv (крок 12)

Якщо оптимум виявиться на краю (вага 0.0 або 1.0) — скрипт скаже про це:
це означає, що одна з моделей нічого не додає, і змішувати нема чого.
"""
import argparse, json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pandas as pd

from model import fit_alpha_on_oof, report_cv, targets_from_train
from paths import find_train, sniff_sep
from scoring import CELLS


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", default=None)
    p.add_argument("--oof-lgbm", default="models/oof_lgbm.csv")
    p.add_argument("--oof-lm", default="models/lm_rnafm/oof_lm.csv")
    p.add_argument("--out", default="models/ensemble_rnafm.json")
    a = p.parse_args()

    src = find_train(a.train)
    df = pd.read_csv(src, sep=sniff_sep(src)).set_index("guid")
    y = targets_from_train(df)
    cols = list(CELLS)

    A = pd.read_csv(a.oof_lgbm, index_col=0)[cols].reindex(df.index)
    B = pd.read_csv(a.oof_lm, index_col=0)[cols].reindex(df.index)
    if B.isna().all().all():
        raise SystemExit("OOF мовної моделі порожній — крок 12 не доїхав")

    print("ЛИШЕ БУСТИНГ:")
    r_a = report_cv(y, A, fit_alpha_on_oof(y, A))
    print("\nЛИШЕ МОВНА МОДЕЛЬ:")
    r_b = report_cv(y, B, fit_alpha_on_oof(y, B))

    print("\nпошук ваги…")
    best = (1.0, r_a["total_automatic"], None)
    for w in np.arange(0.0, 1.001, 0.05):
        mix = A * w + B * (1 - w)
        al = fit_alpha_on_oof(y, mix)
        sc = report_cv(y, mix, al, verbose=False)["total_automatic"]
        if sc > best[1]:
            best = (float(w), sc, al)
    w, sc, al = best

    if al is None:
        print("  змішування не допомагає — лишайте самий бустинг")
        return
    print(f"  вага бустингу {w:.2f}, мовної моделі {1-w:.2f}")
    if w in (0.0, 1.0):
        print("  увага: оптимум на краю — одна з моделей не додає нічого")

    print("\nАНСАМБЛЬ:")
    r = report_cv(y, A * w + B * (1 - w), al)
    print(f"\nприріст проти бустингу: {r['total_automatic'] - r_a['total_automatic']:+.2f} бала")

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump({"w_lgbm": w, "alpha": al, "lgbm": r_a["total_automatic"],
               "lm": r_b["total_automatic"], "ensemble": r["total_automatic"]},
              open(a.out, "w"), indent=2)
    print(f"збережено: {a.out}")


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()
