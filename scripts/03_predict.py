#!/usr/bin/env python3
"""
Крок 3. ВИМОГА: CSV у форматі сабміту БЕЗ прогнозів → той самий формат З прогнозами.
Застосовує ті самі надбудови, що були при навчанні (ембединги, дискримінатор).
"""
import argparse, os, pickle, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pandas as pd

import discriminator
from features import build_table
from paths import find_template, find_train, sniff_sep
from scoring import to_submission, validate_predictions

def main():
    for s in (sys.stdout, sys.stderr):   # консоль Windows (cp1251) падає на «→»
        try: s.reconfigure(encoding="utf-8", errors="replace")
        except AttributeError: pass
    p = argparse.ArgumentParser()
    p.add_argument("--input", default=None)
    p.add_argument("--output", default="submission/submission_Team.csv")
    p.add_argument("--model", default="models/ires_model.pkl")
    p.add_argument("--device", default="auto")
    p.add_argument("--jobs", type=int, default=max(os.cpu_count() - 1, 1))
    a = p.parse_args()

    in_path = find_template(a.input)
    print(f"читаю шаблон: {in_path}")
    df = pd.read_csv(in_path, sep=sniff_sep(in_path))
    if "sequence" not in df.columns:
        src = find_train(None)
        ref = pd.read_csv(src, sep=sniff_sep(src))[["guid", "sequence"]]
        before = len(df); df = df.merge(ref, on="guid", how="left")
        missing = int(df["sequence"].isna().sum())
        print(f"колонки sequence у шаблоні немає; підтягнув з {src}: знайдено {before-missing}/{before}")
        if missing:
            raise SystemExit(f"не знайшов послідовності для {missing} guid — покладіть файл "
                             f"бенчмарку з колонками guid+sequence у data/raw/")

    obj = pickle.load(open(a.model, "rb"))
    bundle = obj if isinstance(obj, dict) else {"model": obj, "aux_model": None, "lm": None}
    model = bundle["model"]

    # --- порівняння з тренуванням: якщо бенчмарк несхожий, краще знати ДО сабміту
    try:
        tsrc = find_train(None)
        tr = pd.read_csv(tsrc, sep=sniff_sep(tsrc))
        def _stats(ser):
            u = ser.astype(str).str.upper()
            L = u.str.len()
            gc = u.apply(lambda x: (x.count("G") + x.count("C")) / max(len(x), 1))
            return L, gc
        Lt, gt = _stats(tr["sequence"]); Lb, gb = _stats(df["sequence"])
        print(f"\nдовжина  тренування {Lt.quantile(.05):.0f}-{Lt.quantile(.95):.0f} "
              f"(медіана {Lt.median():.0f})   бенчмарк {Lb.quantile(.05):.0f}-{Lb.quantile(.95):.0f} "
              f"(медіана {Lb.median():.0f})")
        print(f"GC       тренування {gt.median():.3f}   бенчмарк {gb.median():.3f}")
        out_of_range = int(((Lb < Lt.min()) | (Lb > Lt.max())).sum())
        if out_of_range:
            print(f"УВАГА: {out_of_range} послідовностей поза діапазоном довжин тренування — "
                  f"для них прогноз це екстраполяція")
        if abs(gb.median() - gt.median()) > 0.05:
            print("УВАГА: медіанний GC помітно відрізняється — можливий зсув домену, "
                  "згадайте це в розділі обмежень")
    except Exception as e:
        print(f"(порівняння з тренуванням пропущено: {type(e).__name__})")

    X = build_table(df["sequence"].tolist(), df["guid"].tolist(), n_jobs=a.jobs)

    if bundle.get("lm"):
        from lm import embed
        cfg = bundle["lm"]
        print(f"ембединги {cfg['backbone']}…")
        E, _ = embed(df["sequence"].tolist(), df["guid"].tolist(), backbone=cfg["backbone"],
                     max_len=cfg["max_len"], device=a.device, pca=cfg["pca"], verbose=False)
        X = pd.concat([X, E], axis=1)

    if bundle.get("aux_model") is not None:
        X = discriminator.apply_discriminator(X, bundle["aux_model"])

    Xfull = X
    X = X.reindex(columns=model.feature_names, fill_value=0.0)
    pred = model.predict_log2(X)

    if bundle.get("twostage") is not None:
        import twostage
        st = bundle["twostage"]
        print(f"надбудова: режим={st['mode']} w_clf={st['w_clf']:.1f} w_reg={st['w_reg']:.1f} "
              f"alpha={list(st['alpha'].values())[0]:.2f}  (на CV давала "
              f"{st['oof_total']:.2f}/75)")
        pred = twostage.apply_state(st, Xfull, pred)

    sub = to_submission(pred)
    validate_predictions(sub)

    out = df[["guid", "sequence"]].copy()
    for col in ["rel_mtubes", "rel_tcell", "rel_hepa"]:
        out[col] = sub[col].to_numpy()
    os.makedirs(os.path.dirname(a.output) or ".", exist_ok=True)
    out.to_csv(a.output, index=False)
    print(f"записано {len(out)} рядків → {a.output}")
    print(out.head(3).to_string(index=False))


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()   # потрібне на Windows
    main()
