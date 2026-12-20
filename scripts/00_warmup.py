#!/usr/bin/env python3
"""
Крок 0 (warm-up deliverable). Збирає навчальний набір, будує негативи,
рахує розподіли і пише reports/warmup_composition.md.

Це окремий пункт умови: таблиця складу + абзац про стратегію позитивів і негативів
+ розподіли довжини, GC і структурних ознак.
"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pandas as pd

from negatives import build_negatives, composition_report
from paths import find_train, sniff_sep

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", default=None)
    p.add_argument("--external", action="store_true", help="спробувати завантажити Rfam/IRESite")
    p.add_argument("--mix", default="matched=0.6,dinuc=0.3,mono=0.1")
    p.add_argument("--jobs", type=int, default=max(os.cpu_count() - 1, 1))
    p.add_argument("--out-neg", default="data/interim/negatives.csv")
    p.add_argument("--out-report", default="reports/warmup_composition.md")
    a = p.parse_args()

    src = find_train(a.train)
    df = pd.read_csv(src, sep=sniff_sep(src))
    print(f"тренувальних послідовностей: {len(df)}")

    ext = pd.DataFrame()
    if a.external:
        from external import assemble_external
        print("\nзовнішні позитиви (Rfam / IRESite)…")
        ext = assemble_external()
        print(f"  зібрано: {len(ext)}")
        if len(ext):
            os.makedirs("data/interim", exist_ok=True)
            ext.to_csv("data/interim/external_positives.csv", index=False)

    mix = {k: float(v) for k, v in (x.split("=") for x in a.mix.split(","))}
    print(f"\nнегативи, пропорція {mix}")
    neg = build_negatives(df["sequence"].tolist(), df["guid"].tolist(), mix=mix, n_jobs=a.jobs)
    os.makedirs(os.path.dirname(a.out_neg), exist_ok=True)
    neg.to_csv(a.out_neg, index=False)
    print(f"  записано {len(neg)} → {a.out_neg}")

    # розподіли
    seqs = df["sequence"].str.upper()
    L = seqs.str.len()
    gc = seqs.apply(lambda s: (s.count("G") + s.count("C")) / max(len(s), 1))
    act = [c for c in ["active_mtubes", "active_tcell", "active_hepa"] if c in df.columns]

    lines = [
        "# Warm-up: склад навчального набору", "",
        "## Таблиця складу", "", composition_report(df.assign(label=1), neg), "",
        "## Розподіли", "",
        f"- довжина: медіана {L.median():.0f}, квартилі {L.quantile(.25):.0f}–{L.quantile(.75):.0f}, "
        f"діапазон {L.min()}–{L.max()} нт",
        f"- GC: медіана {gc.median():.3f}, квартилі {gc.quantile(.25):.3f}–{gc.quantile(.75):.3f}",
    ]
    if "cluster" in df.columns:
        lines.append(f"- кластерів ідентичності: {df['cluster'].nunique()} на {len(df)} послідовностей "
                     f"(саме за ними робиться GroupKFold)")
    for c in act:
        lines.append(f"- {c}: активних {int(df[c].sum())} з {int(df[c].notna().sum())} "
                     f"({df[c].mean()*100:.1f} %)")

    lines += ["", "## Стратегія позитивів", "",
      "Основа — MPRA-вимірювання Yuria-Pharm: це єдине джерело з КІЛЬКІСНОЮ активністю "
      "саме в трьох цільових типах клітин, тому воно й формує цільову змінну. "
      "Зовнішні джерела (Rfam IRES-родини, IRESite) додаються як позитиви за гомологією — "
      "у них немає порівнянної кількісної активності, і більшість отримана в лінійних "
      "біцистронних репортерах. Умова прямо називає лінійний репортер поганим предиктором "
      "активності в циркулярному контексті, тож ці дані використовуються лише для "
      "допоміжного дискримінатора й доменної адаптації, а не для регресії.", "",
      "## Стратегія негативів", "",
      "Негативи генеруються з самих позитивів перемішуванням трьох рівнів складності. "
      "`mono` руйнує все, крім нуклеотидного складу. `dinuc` зберігає частоти динуклеотидів "
      "(алгоритм Altschul–Erikson) — композиційні ознаки другого порядку вже не видають негатив. "
      "`matched` додатково відбирає з десятків варіантів той, чия вільна енергія згортання "
      "в кільці найближча до оригіналу: така послідовність має ту саму довжину, склад, "
      "частоти динуклеотидів і майже ту саму термодинамічну стабільність, і відрізняється "
      "лише розташуванням мотивів та топологією укладки.", "",
      "Чому це важливо: на легких негативах AUPRC виглядає чудово, а реальна прецизійність "
      "при скринінгу метагеномів нікчемна — модель вчиться відрізняти біологію від білого шуму, "
      "а не IRES від не-IRES. Частка `matched` у наборі є свідомим рішенням команди "
      "і впливає на всі подальші оцінки.", ""]

    os.makedirs("reports", exist_ok=True)
    open(a.out_report, "w", encoding="utf-8").write("\n".join(lines))
    print(f"\nзвіт: {a.out_report}")

    try:
        from rnaseq_itaf import itaf_table, to_report
        t = itaf_table()
        if len(t):
            t.to_csv("reports/itaf_expression.csv")
            open("reports/itaf_expression.md", "w", encoding="utf-8").write(
                "# Білки-помічники (ITAF) у трьох типах клітин\n\n" + to_report(t) + "\n")
            print("ITAF-таблиця: reports/itaf_expression.md")
    except Exception as e:
        print(f"RNA-seq не оброблено ({type(e).__name__}): {e}")


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()   # потрібне на Windows
    main()
