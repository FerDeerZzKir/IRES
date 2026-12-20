#!/usr/bin/env python3
"""
Крок 6. Довчання RNA-мовної моделі з двома головами (сила + відхилення по клітинах).

RTX 4050 Laptop (6 ГБ): --backbone multimolecule/rnafm --batch 8 --max-len 512 влазить.
Якщо вискочить out of memory: --batch 4 --accum 4, далі --max-len 384.

Робити ТІЛЬКИ після того, як крок 5 показав, що ембединги щось додають.
"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import pandas as pd
from lm import finetune
from model import report_cv, targets_from_train, fit_alpha_on_oof
from paths import find_train, sniff_sep

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", default=None)
    p.add_argument("--backbone", default="multimolecule/rnafm")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--accum", type=int, default=2)
    p.add_argument("--max-len", type=int, default=512)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default="models/lm")
    a = p.parse_args()

    src = find_train(a.train); df = pd.read_csv(src, sep=sniff_sep(src)).set_index("guid")
    y = targets_from_train(df)
    groups = df["cluster"] if "cluster" in df.columns else pd.Series(range(len(df)), index=df.index)

    print(f"довчання {a.backbone}: {len(df)} послідовностей, {a.folds} фолдів, "
          f"batch {a.batch}×{a.accum}, max_len {a.max_len}")
    oof, ckpt = finetune(df["sequence"].tolist(), df.index.tolist(), y, groups,
                         backbone=a.backbone, epochs=a.epochs, batch=a.batch, accum=a.accum,
                         lr=a.lr, max_len=a.max_len, device=a.device, n_splits=a.folds,
                         out_dir=a.out)

    print("\nМОВНА МОДЕЛЬ, out-of-fold:")
    report_cv(y, oof, fit_alpha_on_oof(y, oof))
    print(f"\nчекпойнт: {ckpt}\nOOF: {a.out}/oof_lm.csv")
    print("далі: python scripts/07_ensemble.py")


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()   # потрібне на Windows
    main()
