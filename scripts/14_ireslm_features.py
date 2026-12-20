#!/usr/bin/env python3
"""
Крок 14. IRES-LM (Chu et al.) як ознаки. Найдешевший великий приріст із можливих.

Це RNA-FM, довчена авторами на ~46 774 IRES-послідовностях, 10 фолдів.
Ми нічого не навчаємо: беремо її ймовірності й кладемо колонками в LightGBM.

Підготовка. Покласти чекпойнти з папки Google Drive авторів у models/ireslm/:
    IRES_RNAFM_best_model_fold0.pt ... fold9.pt   (по ~380 МБ кожен)
Достатньо навіть трьох-чотирьох фолдів, якщо місця мало — скрипт візьме скільки є.

Запуск:
    python -u scripts/14_ireslm_features.py --folder models/ireslm --batch 4
    python -u scripts/02_train_cv.py --negatives data/interim/negatives.csv \\
            --extra-features data/processed/ireslm_features.csv.gz
"""
import argparse, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pandas as pd

from features import save_table
from ireslm import score_sequences
from paths import find_train, sniff_sep


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", default=None)
    p.add_argument("--folder", default="models/ireslm")
    p.add_argument("--pool", default="bos", choices=["bos", "avg"],
                   help="bos — як у навчальних параметрах авторів (--bos_emb)")
    p.add_argument("--max-len", type=int, default=1024)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--device", default="auto")
    p.add_argument("--hidden", type=int, default=0,
                   help="додати N компонент прихованого представлення голови")
    p.add_argument("--out", default="data/processed/ireslm_features.csv.gz")
    a = p.parse_args()

    src = find_train(a.train)
    df = pd.read_csv(src, sep=sniff_sep(src))
    print(f"{len(df)} послідовностей, пулінг {a.pool}, max_len {a.max_len}")

    F = score_sequences(df["sequence"].tolist(), df["guid"].tolist(),
                        folder=a.folder, pool=a.pool, max_len=a.max_len,
                        batch=a.batch, device=a.device, keep_hidden=a.hidden)
    save_table(F, a.out)
    print(f"\nзаписано {F.shape} → {a.out}")
    print(F[["ireslm_p_mean", "ireslm_p_std"]].describe().round(3).to_string())

    # швидка перевірка осмисленості: чи корелює скор із реальною активністю
    if "log2_hepa" in df.columns:
        from scipy.stats import spearmanr
        d = df.set_index("guid")
        for cell in ["mtubes", "tcell", "hepa"]:
            col = f"log2_{cell}"
            if col not in d.columns:
                continue
            y = pd.to_numeric(d[col], errors="coerce")
            m = y.notna()
            rho = spearmanr(y[m], F["ireslm_p_mean"].reindex(d.index)[m]).statistic
            print(f"  Spearman(ireslm_p_mean, {col}) = {rho:+.3f}")
        print("\n  Якщо всі три близькі до нуля — щось не так із завантаженням ваг")
        print("  або з пулінгом: спробуйте --pool avg.")


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()
