#!/usr/bin/env python3
"""
Крок 8. Скринінг IMG/VR → submission/candidates.csv (рівно 384 рядки).

УВАГА: перед запуском підтвердіть з організаторами, що candidates.csv ще потрібен —
README репозиторію описує оновлений скоринг для MPRA-бенчмарку, а 384 кандидати
згадані в старішому PDF.
"""
import argparse, os, pickle, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import pandas as pd
from paths import find_train, sniff_sep
from screening import nominate, scan

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fasta", required=True, help="IMG/VR contigs, FASTA")
    p.add_argument("--model", default="models/ires_model.pkl")
    p.add_argument("--train", default=None)
    p.add_argument("--n", type=int, default=384)
    p.add_argument("--window", type=int, default=300)
    p.add_argument("--step", type=int, default=150)
    p.add_argument("--jobs", type=int, default=max(os.cpu_count() - 1, 1))
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default="submission/candidates.csv")
    a = p.parse_args()

    obj = pickle.load(open(a.model, "rb"))
    bundle = obj if isinstance(obj, dict) else {"model": obj, "aux_model": None, "lm": None}
    model = bundle["model"]
    src = find_train(a.train); train = pd.read_csv(src, sep=sniff_sep(src))
    if bundle.get("lm"):
        print("УВАГА: модель навчена з ембедингами мовної моделі. Для вікон вони рахуються\n"
              "       теж — це найдовша частина скану. Без GPU плануйте години.")

    print(f"скан {a.fasta}, вікно {a.window} крок {a.step}")
    scored = scan(a.fasta, model, size=a.window, step=a.step, jobs=a.jobs, bundle=bundle,
                  device=a.device)
    if not len(scored):
        raise SystemExit("жодне вікно не пройшло фільтр — перевірте FASTA")
    print(f"вікон у відборі: {len(scored)}")

    cand = nominate(scored, train, n=a.n)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    cols = ["guid", "contig", "start", "sequence", "strength",
            "pred_mtubes", "pred_tcell", "pred_hepa", "ires_class", "cluster", "rationale"]
    cand[[c for c in cols if c in cand.columns]].to_csv(a.out, index=False)
    print(f"записано {len(cand)} рядків → {a.out}")
    print(f"унікальних кластерів: {cand['cluster'].nunique()}   класів: {cand['ires_class'].nunique()}")
    if len(cand) < a.n:
        print(f"УВАГА: вийшло {len(cand)} замість {a.n} — збільште keep_top або послабте фільтр")


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()   # потрібне на Windows
    main()
