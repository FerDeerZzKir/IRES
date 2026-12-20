#!/usr/bin/env python3
"""Крок 7. Злиття бустингу й мовної моделі, вага підбирається під формулу скорингу."""
import argparse, json, os, pickle, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import pandas as pd
from ensemble import blend, search_weight
from model import report_cv, targets_from_train
from paths import find_train, sniff_sep
from scoring import CELLS

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", default=None)
    p.add_argument("--oof-lgbm", default="models/oof_lgbm.csv")
    p.add_argument("--oof-lm", default="models/lm/oof_lm.csv")
    p.add_argument("--out", default="models/ensemble.json")
    a = p.parse_args()

    src = find_train(a.train); df = pd.read_csv(src, sep=sniff_sep(src)).set_index("guid")
    y = targets_from_train(df)
    A = pd.read_csv(a.oof_lgbm, index_col=0)[list(CELLS)]
    B = pd.read_csv(a.oof_lm, index_col=0)[list(CELLS)]

    print("ЛИШЕ БУСТИНГ:");       report_cv(y, A)
    print("\nЛИШЕ МОВНА МОДЕЛЬ:"); report_cv(y, B)
    w, info = search_weight(y, A, B)
    print("\nАНСАМБЛЬ:");          report_cv(y, blend(A, B, w), info["alpha"])

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump({"w_lgbm": w, "alpha": info["alpha"], "score": info["score"]},
              open(a.out, "w"), indent=2)
    print(f"\nзбережено: {a.out}")


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()   # потрібне на Windows
    main()
