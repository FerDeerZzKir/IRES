"""
Пошук файлів організатора. Їх можна покласти в data/raw/ як завгодно —
хоч розпакувати туди весь репозиторій хакатону, хоч окремими файлами.
"""
from __future__ import annotations

import os
from pathlib import Path

RAW = Path("data/raw")


def _walk(root: Path):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        for fn in filenames:
            yield Path(dirpath) / fn


def find_train(explicit: str | None = None) -> Path:
    """Тренувальний TSV: за назвою, інакше будь-який TSV з колонками guid+sequence."""
    if explicit and Path(explicit).exists():
        return Path(explicit)

    cands = [p for p in _walk(RAW) if p.suffix.lower() in (".tsv", ".txt", ".csv")]
    named = [p for p in cands if "train" in p.name.lower() and "ires" in p.name.lower()]
    if named:
        return named[0]

    for p in sorted(cands, key=lambda x: -x.stat().st_size):
        try:
            head = p.read_text(errors="ignore").split("\n", 1)[0].lower()
        except Exception:
            continue
        if "guid" in head and "sequence" in head and "rel_" in head:
            return p
    raise FileNotFoundError(
        f"не знайшов тренувальний файл у {RAW}/ — покладіть туди "
        f"WinOmicsHack_YP_IRES_train.tsv (можна в підпапці) або вкажіть --train"
    )


def find_template(explicit: str | None = None) -> Path:
    """Шаблон сабміту: CSV з колонками guid і rel_*, без заповнених прогнозів."""
    if explicit and Path(explicit).exists():
        return Path(explicit)

    cands = [p for p in _walk(RAW) if p.suffix.lower() in (".csv", ".tsv")]
    named = [p for p in cands if "submission" in p.name.lower() or "template" in p.name.lower()]
    for p in named + cands:
        try:
            head = p.read_text(errors="ignore").split("\n", 1)[0].lower()
        except Exception:
            continue
        if "guid" in head and "rel_" in head and "log2_" not in head:
            return p
    raise FileNotFoundError(f"не знайшов шаблон сабміту у {RAW}/ — вкажіть --input")


def sniff_sep(path: Path) -> str:
    head = path.read_text(errors="ignore").split("\n", 1)[0]
    return "\t" if head.count("\t") > head.count(",") else ","
