#!/usr/bin/env python3
"""
Крок 4. Експорт даних для демо-сторінки: demo/data.js

Пише ЯК JAVASCRIPT, а не JSON, щоб demo/index.html відкривався подвійним кліком
з файлової системи. Браузер блокує fetch() для file:// — <script src> не блокує.
"""
import argparse, json, os, pickle, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pandas as pd

from features import ITAF_MOTIFS, load_table, to_rna
from model import targets_from_train
from paths import find_train, sniff_sep
from scoring import CELLS

try:
    import RNA
except ImportError:
    RNA = None

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", default=None)
    p.add_argument("--features", default="data/processed/features_train.csv.gz")
    p.add_argument("--model", default="models/ires_model.pkl")
    p.add_argument("--out", default="demo/data.js")
    p.add_argument("--n", type=int, default=60, help="скільки послідовностей покласти в демо")
    a = p.parse_args()

    src = find_train(a.train)
    df = pd.read_csv(src, sep=sniff_sep(src)).set_index("guid")
    X = load_table(a.features).reindex(df.index)
    y = targets_from_train(df)

    obj = pickle.load(open(a.model, "rb"))
    model = obj["model"] if isinstance(obj, dict) else obj
    X = X.reindex(columns=model.feature_names, fill_value=0.0)
    pred = model.predict_log2(X)

    # найактивніші + найбільш контрастні між типами клітин — їх цікаво дивитись
    spread = pred.max(axis=1) - pred.min(axis=1)
    pick = (pred.mean(axis=1) + spread).sort_values(ascending=False).head(a.n).index


    def fold_circ(seq: str):
        if RNA is None or len(seq) < 20 or "N" in seq:
            return "", [], None
        md = RNA.md(); md.circ = 1
        fc = RNA.fold_compound(seq, md)
        struct, mfe = fc.mfe()
        stack, pairs = [], []
        for i, ch in enumerate(struct):
            if ch == "(":
                stack.append(i)
            elif ch == ")" and stack:
                pairs.append([stack.pop(), i])
        return struct, pairs, round(mfe, 1)


    records = []
    for guid in pick:
        seq = to_rna(str(df.loc[guid, "sequence"]))
        struct, pairs, mfe = fold_circ(seq)
        motifs = [
            {"name": name, "start": m.start(), "end": m.end()}
            for name, pat in ITAF_MOTIFS.items()
            for m in re.finditer(pat, seq)
        ]
        rec = {
            "guid": str(guid),
            "seq": seq,
            "len": len(seq),
            "gc": round((seq.count("G") + seq.count("C")) / max(len(seq), 1), 3),
            "mfe": mfe,
            "struct": struct,
            "pairs": pairs,
            "motifs": motifs[:400],
            "augs": [m.start() for m in re.finditer("AUG", seq)],
            "pred": {c: round(float(pred.loc[guid, c]), 3) for c in CELLS},
        }
        if y.loc[guid].notna().any():
            rec["true"] = {c: (None if pd.isna(y.loc[guid, c]) else round(float(y.loc[guid, c]), 3))
                           for c in CELLS}
        records.append(rec)

    imp = model.importance(20).reset_index().rename(columns={"index": "feature"})
    cv = json.load(open("reports/cv_report.json")) if os.path.exists("reports/cv_report.json") else None

    payload = {
        "generated_from": str(src),
        "n_total": int(len(df)),
        "cv": cv,
        "importance": imp.to_dict(orient="records"),
        "sequences": records,
    }
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        fh.write("window.DEMO_DATA = ")
        json.dump(payload, fh, ensure_ascii=False)
        fh.write(";\n")
    print(f"записано {len(records)} послідовностей → {a.out}  ({os.path.getsize(a.out)/1024:.0f} КБ)")
    print("відкрийте demo/index.html у браузері")


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()   # потрібне на Windows
    main()
