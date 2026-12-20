#!/usr/bin/env python3
"""
Крок 12. Довчання RNA-FM із двома головами. Запускати в Google Colab (GPU).

    !pip install -q rna-fm
    !python -u scripts/12_finetune_rnafm.py --epochs 4 --batch 4 --accum 4

Пам'ять. RNA-FM t12 це ~100M параметрів.
    T4 (16 ГБ):   --batch 4 --accum 4 --max-len 512   влазить
    L4 / A100:    --batch 8 --accum 2 --max-len 512
    при out of memory: спершу --batch 2 --accum 8, потім --max-len 384

Час. П'ять фолдів плюс фінальна модель це шість прогонів навчання.
На T4 з 1686 послідовностями і 4 епохами орієнтовно 40-70 хвилин.
Якщо часу мало: --folds 3 --epochs 3, буде вдвічі швидше й трохи гірше.

Після цього:  python scripts/13_ensemble_rnafm.py
"""
import argparse, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pandas as pd

from lm_rnafm import finetune
from model import fit_alpha_on_oof, report_cv, targets_from_train
from paths import find_train, sniff_sep


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", default=None)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--accum", type=int, default=4)
    p.add_argument("--max-len", type=int, default=512)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--head-lr", type=float, default=1e-3)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default="models/lm_rnafm")
    p.add_argument("--weights", default=None,
                   help="шлях до RNA-FM_pretrained.pth")
    p.add_argument("--freeze", type=int, default=0,
                   help="заморозити перші N з 12 шарів: менше VRAM і менше перенавчання")
    p.add_argument("--no-final", action="store_true",
                   help="не вчити фінальну модель на всіх даних (швидше, але нічим прогнозувати)")
    a = p.parse_args()

    src = find_train(a.train)
    df = pd.read_csv(src, sep=sniff_sep(src)).set_index("guid")
    if "cluster" not in df.columns:
        raise SystemExit("немає колонки cluster — без неї GroupKFold не захищає від витоку")
    y = targets_from_train(df)

    print(f"довчання RNA-FM: {len(df)} послідовностей, {a.folds} фолдів, "
          f"{a.epochs} епох, batch {a.batch}x{a.accum}, max_len {a.max_len}")

    oof, ckpt = finetune(df["sequence"].tolist(), df.index.tolist(), y, df["cluster"],
                         epochs=a.epochs, batch=a.batch, accum=a.accum, lr=a.lr,
                         head_lr=a.head_lr, max_len=a.max_len, device=a.device,
                         n_splits=a.folds, out_dir=a.out, train_final=not a.no_final,
                         weights=a.weights, freeze=a.freeze)

    print("\nМОВНА МОДЕЛЬ, out-of-fold:")
    report_cv(y, oof, fit_alpha_on_oof(y, oof))
    print(f"\nOOF: {a.out}/oof_lm.csv")
    if ckpt:
        print(f"фінальна модель: {ckpt}")
    print("\nдалі: python scripts/13_ensemble_rnafm.py")


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()
