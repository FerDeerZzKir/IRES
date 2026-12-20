#!/usr/bin/env python3
"""
Крок 16. Перевірка готовності до видачі бенчмарку — і перевірка самого сабміту.

Два режими.

1. РЕПЕТИЦІЯ (до видачі даних). Робить підставний бенчмарк із тренувальних
   послідовностей, проганяє весь шлях подачі й перевіряє формат:
       python scripts/16_check_submission.py --rehearse 60

2. ПЕРЕВІРКА СПРАВЖНЬОГО САБМІТУ (після того, як 03_predict відпрацював):
       python scripts/16_check_submission.py --file submission/submission_Team.csv

Що перевіряється, за умовою організатора:
  * рівно колонки guid, sequence, rel_mtubes, rel_tcell, rel_hepa, у цьому порядку
  * значення — відношення, скінченні й СТРОГО додатні (нуль і від'ємне відхиляються)
  * кількість рядків збігається з вхідним файлом, guid не загубилися й не дублюються
  * жодного NaN
"""
import argparse, os, subprocess, sys, tempfile, time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pandas as pd

from paths import find_train, sniff_sep

REQUIRED = ["guid", "sequence", "rel_mtubes", "rel_tcell", "rel_hepa"]
BENCHMARK_N = 430          # зі scoring_leaflet.pdf


def check_file(path: str, expect_guids=None) -> bool:
    print(f"\nперевірка {path}")
    if not os.path.exists(path):
        print("  ПРОВАЛ: файлу немає")
        return False
    df = pd.read_csv(path)
    ok = True

    cols = list(df.columns)
    if cols == REQUIRED:
        print(f"  колонки: OK ({', '.join(cols)})")
    else:
        print(f"  ПРОВАЛ колонки: {cols}\n            треба:  {REQUIRED}")
        ok = False

    for c in REQUIRED[2:]:
        if c not in df.columns:
            continue
        v = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float)
        n_nan = int(np.isnan(v).sum())
        n_inf = int(np.isinf(v).sum())
        n_nonpos = int((v <= 0).sum())
        if n_nan or n_inf or n_nonpos:
            print(f"  ПРОВАЛ {c}: NaN {n_nan}, inf {n_inf}, <=0 {n_nonpos}")
            ok = False
        else:
            print(f"  {c}: OK  медіана {np.median(v):.3f}, "
                  f"діапазон {v.min():.4g}–{v.max():.4g}")

    if "guid" in df.columns:
        dup = int(df["guid"].duplicated().sum())
        if dup:
            print(f"  ПРОВАЛ: дублікатів guid {dup}")
            ok = False
        if expect_guids is not None:
            missing = set(expect_guids) - set(df["guid"])
            extra = set(df["guid"]) - set(expect_guids)
            if missing or extra:
                print(f"  ПРОВАЛ guid: немає {len(missing)}, зайвих {len(extra)}")
                ok = False
            else:
                print(f"  guid: усі {len(df)} на місці й у тому самому складі")
    print(f"  рядків: {len(df)}")
    return ok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rehearse", type=int, default=0,
                   help="скільки тренувальних послідовностей узяти як підставний бенчмарк")
    p.add_argument("--file", default=None, help="перевірити готовий сабміт")
    p.add_argument("--model", default="models/ires_model.pkl")
    a = p.parse_args()

    if a.file:
        sys.exit(0 if check_file(a.file) else 1)

    n = a.rehearse or 60
    print("=" * 64)
    print(f"РЕПЕТИЦІЯ ВИДАЧІ: {n} послідовностей через увесь шлях подачі")
    print("=" * 64)

    if not os.path.exists(a.model):
        print(f"ПРОВАЛ: немає {a.model} — спершу 02_train_cv.py")
        sys.exit(1)
    import pickle
    b = pickle.load(open(a.model, "rb"))
    keys = sorted(b) if isinstance(b, dict) else ["(старий формат, не словник)"]
    print(f"бандл: {keys}")
    if isinstance(b, dict) and "twostage" not in b:
        print("  УВАГА: надбудови в бандлі немає — сабміт піде БЕЗ неї (−1.6 бала).")
        print("         Спершу прожени 09_twostage.py")

    src = find_train(None)
    tr = pd.read_csv(src, sep=sniff_sep(src)).sample(n, random_state=0)
    tmp = tempfile.mkdtemp()
    fake = os.path.join(tmp, "benchmark.csv")
    out = os.path.join(tmp, "submission.csv")
    tr[["guid", "sequence"]].to_csv(fake, index=False)
    print(f"підставний бенчмарк: {fake}")

    t0 = time.time()
    r = subprocess.run([sys.executable, "-u",
                        os.path.join(os.path.dirname(__file__), "03_predict.py"),
                        "--input", fake, "--output", out],
                       capture_output=True, text=True,
                       encoding="utf-8", errors="replace")   # 03_predict пише utf-8
    dt = time.time() - t0
    tail = (r.stdout or "").strip().splitlines()[-6:]
    for line in tail:
        print("   │ " + line)
    if r.returncode != 0:
        print("\nПРОВАЛ: 03_predict.py завершився з помилкою")
        print((r.stderr or "")[-1500:])
        sys.exit(1)

    ok = check_file(out, expect_guids=tr["guid"].tolist())
    per = dt / n
    print(f"\nчас: {dt:.0f} с на {n} послідовностей ({per:.2f} с кожна)")
    print(f"оцінка на справжній бенчмарк ({BENCHMARK_N} послідовностей): "
          f"{per * BENCHMARK_N / 60:.1f} хв")
    print("\n" + ("ГОТОВО ДО ВИДАЧІ" if ok else "Є ПРОБЛЕМИ, див. вище"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()
