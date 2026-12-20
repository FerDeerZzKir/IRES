#!/usr/bin/env python3
"""Крок 1. Таблиця організатора → таблиця ознак."""
import argparse, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pandas as pd
from features import build_table, save_table, HAS_VIENNA
from paths import find_train, sniff_sep

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default=None, help="за замовчуванням шукається в data/raw/")
    p.add_argument("--output", default="data/processed/features_train.csv.gz")
    p.add_argument("--jobs", type=int, default=max(os.cpu_count() - 1, 1))
    a = p.parse_args()

    src_path = find_train(a.input)
    print(f"читаю: {src_path}")
    df = pd.read_csv(src_path, sep=sniff_sep(src_path))
    assert {"guid", "sequence"} <= set(df.columns), f"потрібні колонки guid і sequence, є: {list(df.columns)[:10]}"

    print(f"послідовностей: {len(df)}   ViennaRNA: {'так' if HAS_VIENNA else 'НІ — структурні ознаки будуть порожні'}")
    t0 = time.time()
    X = build_table(df["sequence"].tolist(), df["guid"].tolist(), n_jobs=a.jobs)

    save_table(X, a.output)
    print(f"ознак: {X.shape[1]}   записано: {a.output}   час: {time.time()-t0:.0f} с")


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()   # потрібне на Windows
    main()
