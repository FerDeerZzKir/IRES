"""
RNA-seq трьох типів клітин → рівні білків-помічників (ITAF).

Призначення — ПОЯСНЕННЯ, а не ознаки. Типів клітин лише три, і кожен має власну
модель відхилення: вона сама вивчить потрібну вагу мотиву, і явне множення на
експресію нової інформації не дає. Зате ця таблиця відповідає на питання журі
«чому модель бачить різницю між клітинами» — і це розділ біології у звіті.

Додати як ознаки все ж можна (--as-features у скрипті), але очікування
мають бути тверезі.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# Панель ITAF і загальних факторів ініціації. Символи генів.
ITAF_PANEL = [
    "PTBP1", "PTBP2", "PCBP1", "PCBP2", "HNRNPA1", "HNRNPC", "SSB", "EIF4G1",
    "EIF4G2", "EIF4A1", "EIF3A", "PA2G4", "NCL", "SRSF1", "HNRNPK", "DDX3X",
    "RPS25", "ELAVL1", "SYNCRIP", "GEMIN5",
]
CELL_OF_SERIES = {"GSE81965": "mtubes", "GSE146023": "hepa", "GSE245739": "tcell"}


def _find(root: Path, *needles) -> Path | None:
    for p in root.rglob("*"):
        if p.is_file() and all(n.lower() in p.name.lower() for n in needles):
            return p
    return None


def load_counts(root: str = "data/raw") -> tuple[pd.DataFrame, pd.DataFrame]:
    """counts_all_celltypes.tsv + gene_info.tsv з розширеного датасету."""
    root = Path(root)
    cf = _find(root, "counts_all") or _find(root, "counts")
    gf = _find(root, "gene_info")
    if cf is None:
        raise FileNotFoundError("не знайшов матрицю лічильників у data/raw/ (extension_rnaseq)")
    counts = pd.read_csv(cf, sep="\t", index_col=0)
    genes = pd.read_csv(gf, sep="\t") if gf is not None else pd.DataFrame()
    return counts, genes


def cpm(counts: pd.DataFrame) -> pd.DataFrame:
    """Сирі лічильники → CPM. Обов'язково: глибина секвенування в трьох серіях різна."""
    return counts / counts.sum(axis=0) * 1e6


def itaf_table(root: str = "data/raw", meta_path: str | None = None) -> pd.DataFrame:
    """
    Таблиця: рядки — гени панелі, колонки — типи клітин, значення — log2(CPM+1).
    Саме її показують у звіті поруч із важливістю мотивів.
    """
    counts, genes = load_counts(root)
    c = cpm(counts)

    sym2id = {}
    if len(genes):
        cols = {x.lower(): x for x in genes.columns}
        gid = cols.get("geneid") or cols.get("gene_id") or genes.columns[0]
        sym = cols.get("symbol") or cols.get("gene_symbol") or genes.columns[-1]
        sym2id = dict(zip(genes[sym].astype(str).str.upper(), genes[gid].astype(str)))

    meta = Path(meta_path) if meta_path else _find(Path(root), "sample_metadata")
    sample_cell = {}
    if meta is not None and meta.exists():
        m = pd.read_csv(meta, sep="\t")
        low = {x.lower(): x for x in m.columns}
        gsm = low.get("gsm") or low.get("sample") or m.columns[0]
        ser = low.get("series") or low.get("gse")
        cell = low.get("cell_type") or low.get("celltype") or low.get("cell")
        for _, r in m.iterrows():
            if cell and pd.notna(r.get(cell)):
                sample_cell[str(r[gsm])] = str(r[cell])
            elif ser:
                sample_cell[str(r[gsm])] = CELL_OF_SERIES.get(str(r[ser]), "unknown")

    rows = {}
    for g in ITAF_PANEL:
        gid = sym2id.get(g)
        if gid is None or gid not in c.index.astype(str).tolist():
            idx = [i for i in c.index.astype(str) if i == str(gid)]
            if not idx:
                continue
        vals = c.loc[c.index.astype(str) == str(gid)]
        if not len(vals):
            continue
        s = vals.iloc[0]
        per_cell = {}
        for sample, v in s.items():
            cell = sample_cell.get(str(sample), "unknown")
            per_cell.setdefault(cell, []).append(v)
        rows[g] = {k: float(np.log2(np.mean(v) + 1)) for k, v in per_cell.items()}

    df = pd.DataFrame(rows).T.sort_index()
    df.index.name = "gene"
    return df


def to_report(df: pd.DataFrame) -> str:
    if not len(df):
        return "_RNA-seq не знайдено або панель не зіставилася з GeneID._"
    cells = [c for c in ["mtubes", "tcell", "hepa"] if c in df.columns] or list(df.columns)
    out = ["| ген (ITAF) | " + " | ".join(cells) + " | найвищий у |", "|---" * (len(cells) + 2) + "|"]
    for g, r in df.iterrows():
        vals = [r.get(c, np.nan) for c in cells]
        top = cells[int(np.nanargmax(vals))] if np.isfinite(vals).any() else "—"
        out.append(f"| {g} | " + " | ".join(f"{v:.2f}" if np.isfinite(v) else "—" for v in vals) + f" | **{top}** |")
    out.append("\n_log2(CPM+1). Призначення — інтерпретація, не ознаки: див. розділ про обмеження._")
    return "\n".join(out)
