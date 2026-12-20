#!/usr/bin/env python3
"""
Крок 5. Заморожені ембединги RNA-мовної моделі → колонки ознак.
Нічого не навчається. Пів години, нульовий ризик. Робити ПЕРЕД довчанням.
"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import pandas as pd
from features import save_table
from lm import embed
from paths import find_train, sniff_sep

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", default=None)
    p.add_argument("--backbone", default="multimolecule/rnafm",
                   help="multimolecule/rnafm (100M, за замовчуванням) | multimolecule/rinalmo (650M, лише ембединги)")
    p.add_argument("--max-len", type=int, default=512)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--components", type=int, default=32)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default="data/processed/lm_embeddings.csv.gz")
    a = p.parse_args()

    src = find_train(a.train); df = pd.read_csv(src, sep=sniff_sep(src))
    print(f"{len(df)} послідовностей через {a.backbone}")
    E, pca = embed(df["sequence"].tolist(), df["guid"].tolist(), backbone=a.backbone,
                   max_len=a.max_len, batch=a.batch, device=a.device, n_components=a.components)
    save_table(E, a.out)
    import pickle
    os.makedirs("models", exist_ok=True)
    pickle.dump({"pca": pca, "backbone": a.backbone, "max_len": a.max_len},
                open("models/lm_embed.pkl", "wb"))
    print("PCA збережено: models/lm_embed.pkl (потрібна, щоб так само обробити бенчмарк)")
    print(f"записано {E.shape} → {a.out}")
    print("далі: python scripts/02_train_cv.py --lm-embeddings " + a.out)


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()   # потрібне на Windows
    main()
