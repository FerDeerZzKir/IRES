"""
Ознаки послідовності. Один вхід — рядок РНК, один вихід — словник чисел.

Контракт для всієї команди: будь-яка нова група ознак — це функція
    f(seq: str) -> dict[str, float]
і один рядок у FEATURE_FUNCS. Більше нічого міняти не треба.
"""
from __future__ import annotations

import itertools
import re
from collections import Counter

import numpy as np

try:
    import RNA  # ViennaRNA
    HAS_VIENNA = True
except ImportError:          # пайплайн має працювати і без ViennaRNA
    HAS_VIENNA = False

KMER_SIZES = (3, 4)
ALPHABET = "ACGU"


# ----------------------------------------------------------------- утиліти
def to_rna(seq: str) -> str:
    """DNA-алфавіт у датасеті → РНК. Невідомі літери стають N."""
    s = seq.strip().upper().replace("T", "U")
    return re.sub(r"[^ACGU]", "N", s)


def _max_run(seq: str, chars: str) -> int:
    best = cur = 0
    for ch in seq:
        cur = cur + 1 if ch in chars else 0
        best = max(best, cur)
    return best


# ------------------------------------------------------- 1. склад (B)
def f_composition(seq: str) -> dict[str, float]:
    n = max(len(seq), 1)
    c = Counter(seq)
    out = {
        "len": float(len(seq)),
        "log_len": float(np.log10(len(seq) + 1)),
        "gc": (c["G"] + c["C"]) / n,
        "au": (c["A"] + c["U"]) / n,
        "purine": (c["A"] + c["G"]) / n,
        "n_frac": c["N"] / n,
    }
    gc_tot = c["G"] + c["C"]
    out["gc_skew"] = (c["G"] - c["C"]) / gc_tot if gc_tot else 0.0

    # GC по третинах — чи є локально структурована ділянка
    third = max(len(seq) // 3, 1)
    for i, part in enumerate([seq[:third], seq[third:2 * third], seq[2 * third:]]):
        m = max(len(part), 1)
        out[f"gc_part{i}"] = (part.count("G") + part.count("C")) / m
    return out


def f_kmers(seq: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for k in KMER_SIZES:
        total = max(len(seq) - k + 1, 1)
        counts = Counter(seq[i:i + k] for i in range(len(seq) - k + 1))
        for kmer in map("".join, itertools.product(ALPHABET, repeat=k)):
            out[f"k{k}_{kmer}"] = counts.get(kmer, 0) / total
    return out


# --------------------------------------- 2. сайти білків-помічників (B)
# Спрощені мотиви. Не PWM — лічильники, яких достатньо для бустингу.
ITAF_MOTIFS = {
    "ptbp1_ucuu":   r"UCUU",      # PTBP1 — піримідинові тракти
    "ptbp1_cucu":   r"CUCU",
    "ptbp1_uuuc":   r"UUUC",
    "pcbp2_cccc":   r"CCCC",      # PCBP1/2 — C-багаті ділянки
    "pcbp2_ccuc":   r"CCUC",
    "hnrnpa1_uagg": r"UAGG",      # hnRNP A1
    "hnrnpa1_uaggga": r"UAGGGA",
    "la_uuuu":      r"UUUU",      # La / SSB — полі-U
    "gquad":        r"GGG.{1,7}GGG.{1,7}GGG",   # G-квадруплекси
}


def f_itaf_motifs(seq: str) -> dict[str, float]:
    n = max(len(seq), 1)
    out = {f"itaf_{name}": len(re.findall(pat, seq)) / n * 100
           for name, pat in ITAF_MOTIFS.items()}
    out["pyrimidine_run_max"] = float(_max_run(seq, "CU"))
    out["polyu_run_max"] = float(_max_run(seq, "U"))
    out["polyc_run_max"] = float(_max_run(seq, "C"))
    out["pyrimidine_frac"] = (seq.count("C") + seq.count("U")) / n
    return out


def f_start_codons(seq: str) -> dict[str, float]:
    augs = [m.start() for m in re.finditer("AUG", seq)]
    n = max(len(seq), 1)
    return {
        "n_aug": float(len(augs)),
        "aug_density": len(augs) / n * 100,
        "first_aug_rel": augs[0] / n if augs else 1.0,
        "last_aug_rel": augs[-1] / n if augs else 0.0,
    }


# ------------------------------------------ 3. згортання в кільце (C)
def f_structure(seq: str) -> dict[str, float]:
    """ViennaRNA. Критично: circ=1 — РНК замкнена в кільце, а не лінійна."""
    keys = ["mfe_circ", "mfe_circ_per_nt", "efe_circ", "mfe_lin", "circ_minus_lin",
            "unpaired_frac", "max_stem", "n_hairpins", "aug_accessibility"]
    if not HAS_VIENNA or "N" in seq or len(seq) < 20:
        return dict.fromkeys(keys, np.nan)

    md = RNA.md()
    md.circ = 1
    fc = RNA.fold_compound(seq, md)
    struct, mfe = fc.mfe()
    _, efe = fc.pf()

    fc_lin = RNA.fold_compound(seq)
    _, mfe_lin = fc_lin.mfe()

    n = len(seq)
    unpaired = struct.count(".") / n
    max_stem = _max_run(struct, "(")
    n_hairpins = len(re.findall(r"\(\.+\)", struct))

    augs = [m.start() for m in re.finditer("AUG", seq)]
    if augs:
        i = augs[0]
        win = struct[max(0, i - 10): min(n, i + 13)]
        aug_acc = win.count(".") / max(len(win), 1)
    else:
        aug_acc = np.nan

    return {
        "mfe_circ": mfe, "mfe_circ_per_nt": mfe / n, "efe_circ": efe,
        "mfe_lin": mfe_lin, "circ_minus_lin": mfe - mfe_lin,
        "unpaired_frac": unpaired, "max_stem": float(max_stem),
        "n_hairpins": float(n_hairpins), "aug_accessibility": aug_acc,
    }


# ------------------------------------------------------------- збірка
FEATURE_FUNCS = [f_composition, f_kmers, f_itaf_motifs, f_start_codons, f_structure]


def features(seq: str) -> dict[str, float]:
    """Єдина точка входу. Додати групу ознак = додати функцію у FEATURE_FUNCS."""
    rna = to_rna(seq)
    out: dict[str, float] = {}
    for fn in FEATURE_FUNCS:
        out.update(fn(rna))
    return out


def build_table(sequences, guids, n_jobs: int = 1):
    """Список послідовностей → DataFrame ознак з індексом guid."""
    import pandas as pd
    from concurrent.futures import ProcessPoolExecutor

    if n_jobs == 1:
        rows = [features(s) for s in sequences]
    else:
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            rows = list(ex.map(features, sequences, chunksize=32))
    df = pd.DataFrame(rows, index=pd.Index(guids, name="guid"))
    return df.astype("float32")


def save_table(df, path: str) -> None:
    """CSV.GZ, щоб не тягнути pyarrow. Для 2000 рядків цього більш ніж достатньо."""
    import os
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    df.to_csv(path, index=True)


def load_table(path: str):
    import pandas as pd
    return pd.read_csv(path, index_col=0).astype("float32")


# --------------------------- 4. конформаційний ансамбль (McCaskill, 1990)
# MFE — одна структура. Але РНК існує як РІВНОВАЖНИЙ АНСАМБЛЬ конформацій,
# і функціональною може бути не найстабільніша. Partition function дає
# ймовірності пар основ, ентропію позицій і різноманіття ансамблю.
# Lorenz et al. 2011 (ViennaRNA 2.0) — реалізація.
ENSEMBLE_KEYS = [
    "ens_diversity", "ens_diversity_per_nt", "ens_free_energy_gap",
    "unpaired_mean", "unpaired_std", "unpaired_q10", "unpaired_q90",
    "entropy_mean", "entropy_max", "entropy_std",
    "pmax_mean", "frac_well_determined", "frac_ambiguous",
    "bp_longrange_frac", "bp_shortrange_frac", "mean_bp_span",
    "centroid_mfe_dist", "aug_unpaired_prob", "aug_unpaired_best",
]


def f_ensemble(seq: str) -> dict[str, float]:
    if not HAS_VIENNA or "N" in seq or len(seq) < 25:
        return dict.fromkeys(ENSEMBLE_KEYS, np.nan)
    n = len(seq)
    md = RNA.md()
    md.circ = 1
    fc = RNA.fold_compound(seq, md)
    struct_mfe, mfe = fc.mfe()
    fc.exp_params_rescale(mfe)
    _, efe = fc.pf()

    bpp = np.array(fc.bpp())[1:, 1:]          # верхньотрикутна (i<j)
    P = bpp + bpp.T
    paired = np.clip(P.sum(axis=1), 0.0, 1.0)
    unpaired = 1.0 - paired

    # ентропія позицій: наскільки невизначена доля кожного нуклеотида
    with np.errstate(divide="ignore", invalid="ignore"):
        Q = np.column_stack([P, unpaired])
        logQ = np.where(Q > 1e-12, np.log(np.clip(Q, 1e-12, 1.0)), 0.0)
        entropy = -(Q * logQ).sum(axis=1)

    pmax = P.max(axis=1) if P.shape[1] else np.zeros(n)
    iu = np.triu_indices(n, k=1)
    probs = bpp[iu]
    span = (iu[1] - iu[0])
    sel = probs > 0.01
    total = probs[sel].sum()
    long_frac = float(probs[sel & (span > n * 0.25)].sum() / total) if total > 0 else 0.0
    short_frac = float(probs[sel & (span <= 10)].sum() / total) if total > 0 else 0.0
    mean_span = float((probs[sel] * span[sel]).sum() / total) if total > 0 else 0.0

    centroid, cdist = fc.centroid()
    bp_dist = RNA.bp_distance(struct_mfe, centroid)

    augs = [m.start() for m in re.finditer("AUG", seq)]
    if augs:
        wins = [float(unpaired[max(0, i - 10):min(n, i + 13)].mean()) for i in augs]
        aug_mean, aug_best = float(np.mean(wins)), float(np.max(wins))
    else:
        aug_mean = aug_best = np.nan

    return {
        "ens_diversity": float(fc.mean_bp_distance()),
        "ens_diversity_per_nt": float(fc.mean_bp_distance()) / n,
        "ens_free_energy_gap": float(mfe - efe),       # наскільки MFE домінує в ансамблі
        "unpaired_mean": float(unpaired.mean()),
        "unpaired_std": float(unpaired.std()),
        "unpaired_q10": float(np.quantile(unpaired, 0.10)),
        "unpaired_q90": float(np.quantile(unpaired, 0.90)),
        "entropy_mean": float(entropy.mean()),
        "entropy_max": float(entropy.max()),
        "entropy_std": float(entropy.std()),
        "pmax_mean": float(pmax.mean()),
        "frac_well_determined": float((pmax > 0.9).mean()),   # жорстко зафіксовані пари
        "frac_ambiguous": float(((pmax > 0.1) & (pmax < 0.5)).mean()),
        "bp_longrange_frac": long_frac,                 # дальні контакти: архітектура домену
        "bp_shortrange_frac": short_frac,
        "mean_bp_span": mean_span / n,
        "centroid_mfe_dist": float(bp_dist) / n,        # розходження MFE й центроїда
        "aug_unpaired_prob": aug_mean,                  # доступність старт-кодона
        "aug_unpaired_best": aug_best,
    }


FEATURE_FUNCS.append(f_ensemble)
