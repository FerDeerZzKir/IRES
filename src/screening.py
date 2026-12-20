"""
Скринінг IMG/VR: contigs → вікна → скоринг → кластеризація → 384 кандидати.

Потрібен лише для завдання з candidates.csv. Перед тим як це запускати,
ПЕРЕВІРТЕ з організаторами, чи ця вимога ще актуальна: README репозиторію
посилається на оновлений скоринг для MPRA-бенчмарку, а 384 кандидати описані
в старішому PDF.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from features import build_table, to_rna


def read_fasta_iter(path: str):
    name, buf = None, []
    with open(path, errors="replace") as fh:
        for line in fh:
            if line.startswith(">"):
                if name:
                    yield name, "".join(buf)
                name, buf = line[1:].strip(), []
            elif line.strip():
                buf.append(line.strip())
    if name:
        yield name, "".join(buf)


def windows(seq: str, size: int = 300, step: int = 150, min_len: int = 150):
    seq = to_rna(seq)
    if len(seq) < min_len:
        return
    for i in range(0, max(len(seq) - size + 1, 1), step):
        w = seq[i:i + size]
        if len(w) >= min_len and w.count("N") / len(w) < 0.05:
            yield i, w


def prefilter(seq: str, gc_range=(0.30, 0.75)) -> bool:
    """Грубий фільтр до згортання: воно найдорожче, і більшість вікон його не варті."""
    n = len(seq)
    gc = (seq.count("G") + seq.count("C")) / max(n, 1)
    pyr = (seq.count("C") + seq.count("U")) / max(n, 1)
    return gc_range[0] <= gc <= gc_range[1] and pyr > 0.38


def scan(fasta: str, model, size=300, step=150, keep_top=20000, jobs=1,
         bundle=None, device="auto", verbose=True) -> pd.DataFrame:
    """Повертає таблицю вікон із прогнозом сили IRES (середнє log2 по трьох клітинах)."""
    names, seqs, starts = [], [], []
    for ci, (name, contig) in enumerate(read_fasta_iter(fasta)):
        for off, w in windows(contig, size, step):
            if prefilter(w):
                names.append(name.split()[0]); seqs.append(w); starts.append(off)
        if verbose and ci % 2000 == 0 and ci:
            print(f"    contigs: {ci}  вікон: {len(seqs)}")
    if not seqs:
        return pd.DataFrame()
    guids = [f"{n}:{s}-{s+len(q)}" for n, s, q in zip(names, starts, seqs)]
    if verbose:
        print(f"  вікон після фільтра: {len(seqs)} — рахую ознаки")
    X = build_table(seqs, guids, n_jobs=jobs)

    bundle = bundle or {}
    if bundle.get("lm"):
        from lm import embed
        cfg = bundle["lm"]
        E, _ = embed(seqs, guids, backbone=cfg["backbone"], max_len=cfg["max_len"],
                     device=device, pca=cfg["pca"], verbose=verbose)
        X = pd.concat([X, E], axis=1)
    if bundle.get("aux_model") is not None:
        import discriminator
        X = discriminator.apply_discriminator(X, bundle["aux_model"])

    X = X.reindex(columns=model.feature_names, fill_value=0.0)
    pred = model.predict_log2(X)
    out = pd.DataFrame({"guid": guids, "contig": names, "start": starts,
                        "sequence": seqs, "strength": pred.mean(axis=1).to_numpy()})
    for c in pred.columns:
        out[f"pred_{c}"] = pred[c].to_numpy()
    return out.sort_values("strength", ascending=False).head(keep_top).reset_index(drop=True)


# ------------------------------------------------------- різноманіття класів
def kmer_vec(seq: str, k: int = 4) -> np.ndarray:
    from itertools import product
    from collections import Counter
    idx = {"".join(p): i for i, p in enumerate(product("ACGU", repeat=k))}
    v = np.zeros(len(idx), dtype=np.float32)
    c = Counter(seq[i:i + k] for i in range(len(seq) - k + 1))
    for km, n in c.items():
        if km in idx:
            v[idx[km]] = n
    s = v.sum()
    return v / s if s else v


def greedy_cluster(seqs, threshold: float = 0.85, k: int = 4) -> np.ndarray:
    """
    Жадібна кластеризація за косинусною схожістю k-mer профілів.
    Заміна CD-HIT/MMseqs2, коли їх немає під рукою. Для десятків тисяч вікон вистачає.
    """
    V = np.vstack([kmer_vec(s, k) for s in seqs])
    V /= np.linalg.norm(V, axis=1, keepdims=True).clip(1e-9)
    labels = np.full(len(seqs), -1)
    centers = []
    for i in range(len(seqs)):
        if centers:
            sims = np.asarray(centers) @ V[i]
            j = int(np.argmax(sims))
            if sims[j] >= threshold:
                labels[i] = j
                continue
        labels[i] = len(centers)
        centers.append(V[i])
    return labels


def assign_class(df: pd.DataFrame, train: pd.DataFrame, k: int = 4) -> pd.Series:
    """
    Передбачений клас IRES = родина найближчого за k-mer профілем тренувального
    елемента. Це перенесення анотації за схожістю, НЕ структурна класифікація —
    так і треба написати в обґрунтуванні, анотація в датасеті сама інферена.
    """
    if "family" not in train.columns or not len(train):
        return pd.Series(["unknown"] * len(df), index=df.index)
    T = np.vstack([kmer_vec(to_rna(str(s)), k) for s in train["sequence"]])
    T /= np.linalg.norm(T, axis=1, keepdims=True).clip(1e-9)
    Q = np.vstack([kmer_vec(s, k) for s in df["sequence"]])
    Q /= np.linalg.norm(Q, axis=1, keepdims=True).clip(1e-9)
    nn = (Q @ T.T).argmax(axis=1)
    return pd.Series(train["family"].to_numpy()[nn], index=df.index)


def nominate(scored: pd.DataFrame, train: pd.DataFrame, n: int = 384,
             per_contig: int = 2, cluster_threshold: float = 0.85) -> pd.DataFrame:
    """
    Відбір рівно n кандидатів. Умова вимагає, щоб набір покривав структурно різні
    класи, тому беремо по колу: з кожного кластера найсильнішого, потім другого і так далі.
    Це дає різноманіття замість 384 варіантів одного й того самого елемента.
    """
    df = scored.copy()
    df = df.sort_values("strength", ascending=False)
    df = df.groupby("contig", sort=False).head(per_contig).reset_index(drop=True)
    df["cluster"] = greedy_cluster(df["sequence"].tolist(), cluster_threshold)
    df["ires_class"] = assign_class(df, train)

    picked, rank = [], 0
    while len(picked) < n:
        took = 0
        for _, grp in df.groupby("cluster", sort=False):
            if len(picked) >= n:
                break
            g = grp.sort_values("strength", ascending=False)
            if rank < len(g):
                picked.append(g.iloc[rank]); took += 1
        if took == 0:
            break
        rank += 1
    out = pd.DataFrame(picked).head(n).reset_index(drop=True)
    out["rationale"] = out.apply(
        lambda r: (f"сила {r['strength']:.2f} log2; кластер {r['cluster']}; "
                   f"найближчий клас {r['ires_class']}; "
                   f"профіль по клітинах "
                   f"m={r.get('pred_mtubes', float('nan')):.2f}/"
                   f"t={r.get('pred_tcell', float('nan')):.2f}/"
                   f"h={r.get('pred_hepa', float('nan')):.2f}"), axis=1)
    return out
