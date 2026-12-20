"""
Зовнішні позитивні набори: Rfam (IRES-родини) та IRESite.

Жодних захардкоджених акцесій: список IRES-родин береться з таблиці родин Rfam
за описом. Так воно не зламається, якщо Rfam перенумерує або додасть родину.

Усе кладеться в data/external/. Якщо мережа недоступна — скрипт каже, що саме
завантажити руками, і не падає.
"""
from __future__ import annotations

import gzip
import io
import re
import urllib.request
from pathlib import Path

import pandas as pd

EXT = Path("data/external")
RFAM_FAMILIES = "https://ftp.ebi.ac.uk/pub/databases/Rfam/CURRENT/database_files/family.txt.gz"
RFAM_FASTA = "https://ftp.ebi.ac.uk/pub/databases/Rfam/CURRENT/fasta_files/{acc}.fa.gz"
UA = {"User-Agent": "ires-kse2026/1.0 (academic hackathon)"}
TIMEOUT = 60


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        return r.read()


def read_fasta(text: str) -> list[tuple[str, str]]:
    out, name, buf = [], None, []
    for line in text.splitlines():
        if line.startswith(">"):
            if name:
                out.append((name, "".join(buf)))
            name, buf = line[1:].strip(), []
        elif line.strip():
            buf.append(line.strip())
    if name:
        out.append((name, "".join(buf)))
    return out


# ------------------------------------------------------------------ Rfam
def rfam_ires_families() -> pd.DataFrame:
    """Родини Rfam, в описі яких згадується IRES. Повертає accession + опис."""
    EXT.mkdir(parents=True, exist_ok=True)
    cache = EXT / "rfam_families.tsv"
    if cache.exists():
        return pd.read_csv(cache, sep="\t")
    raw = gzip.decompress(_get(RFAM_FAMILIES)).decode("utf-8", "replace")
    rows = []
    for line in raw.split("\n"):
        f = line.split("\t")
        if len(f) > 10 and f[0].startswith("RF"):
            blob = " ".join(f[1:11])
            if re.search(r"\bIRES\b|internal ribosome entry", blob, re.I):
                rows.append({"accession": f[0], "name": f[1], "description": f[3][:160]})
    df = pd.DataFrame(rows).drop_duplicates("accession")
    df.to_csv(cache, sep="\t", index=False)
    return df


def fetch_rfam_sequences(max_per_family: int = 300) -> pd.DataFrame:
    """Послідовності IRES-родин Rfam. Це ПОЗИТИВИ за гомологією, не за виміряною активністю."""
    fams = rfam_ires_families()
    rows = []
    for _, r in fams.iterrows():
        acc = r["accession"]
        f = EXT / "rfam" / f"{acc}.fa"
        f.parent.mkdir(parents=True, exist_ok=True)
        if not f.exists():
            try:
                f.write_text(gzip.decompress(_get(RFAM_FASTA.format(acc=acc))).decode("utf-8", "replace"))
            except Exception as e:
                print(f"  {acc}: не вдалося ({type(e).__name__})")
                continue
        for i, (name, seq) in enumerate(read_fasta(f.read_text())[:max_per_family]):
            rows.append({"guid": f"RFAM_{acc}_{i}", "sequence": seq.upper().replace("T", "U"),
                         "source": "Rfam", "family_acc": acc, "family": r["name"], "label": 1})
    return pd.DataFrame(rows)


# --------------------------------------------------------------- IRESite
IRESITE_HINT = """
IRESite не має стабільного автоматичного експорту. Завантажте FASTA руками з
http://iresite.org (розділ Download / Export) і покладіть як:
    data/external/iresite/iresite.fasta
Після цього скрипт підхопить його сам.
"""


def load_iresite() -> pd.DataFrame:
    f = EXT / "iresite" / "iresite.fasta"
    if not f.exists():
        print(IRESITE_HINT)
        return pd.DataFrame(columns=["guid", "sequence", "source", "label"])
    return pd.DataFrame([
        {"guid": f"IRESITE_{i}", "sequence": s.upper().replace("T", "U"),
         "source": "IRESite", "name": n[:80], "label": 1}
        for i, (n, s) in enumerate(read_fasta(f.read_text()))
    ])


def assemble_external(min_len: int = 50, max_len: int = 1000) -> pd.DataFrame:
    parts = []
    try:
        parts.append(fetch_rfam_sequences())
    except Exception as e:
        print(f"Rfam недоступний ({type(e).__name__}); працюємо без нього")
    parts.append(load_iresite())
    df = pd.concat([p for p in parts if len(p)], ignore_index=True) if any(len(p) for p in parts) \
        else pd.DataFrame(columns=["guid", "sequence", "source", "label"])
    if len(df):
        L = df["sequence"].str.len()
        df = df[(L >= min_len) & (L <= max_len)].drop_duplicates("sequence").reset_index(drop=True)
    return df
