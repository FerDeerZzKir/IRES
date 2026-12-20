"""
Негативний набір. Умова завдання: «команда формує сама — її вибір є частиною
оцінюваного рішення». Тому тут три СТРАТЕГІЇ різної складності, і скрипт
будує набір із них у заданій пропорції.

Чому це важливо. Легкі негативи (випадкове перемішування нуклеотидів) дають
красивий AUPRC і нікчемну реальну прецизійність: модель вчиться відрізняти
«схоже на біологію» від «білого шуму», а не IRES від не-IRES. Важкі негативи
зберігають склад, довжину і згортання — і змушують модель шукати справжній сигнал.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from features import to_rna

try:
    import RNA
    HAS_VIENNA = True
except ImportError:
    HAS_VIENNA = False


# --------------------------------------------------------- 1. легкі негативи
def shuffle_mono(seq: str, rng) -> str:
    """Перемішування нуклеотидів. Зберігає склад, руйнує все інше. НАЙЛЕГШИЙ негатив."""
    a = list(seq)
    rng.shuffle(a)
    return "".join(a)


# ------------------------------------------------- 2. середні: динуклеотидні
def shuffle_dinuc(seq: str, rng, tries: int = 40) -> str:
    """
    Перемішування зі збереженням частот ДИНУКЛЕОТИДІВ (Altschul–Erikson).
    Стандарт у біоінформатиці: зберігає локальну композиційну структуру,
    тому k-mer-ознаки другого порядку вже не видають негатив одразу.
    Реалізація через ейлерів шлях у графі переходів.
    """
    n = len(seq)
    if n < 4:
        return seq
    for _ in range(tries):
        edges: dict[str, list[str]] = {}
        for i in range(n - 1):
            edges.setdefault(seq[i], []).append(seq[i + 1])
        last = seq[-1]
        # випадкове дерево до вершини last: гарантує ейлерів шлях
        tree: dict[str, str] = {}
        for v in edges:
            if v == last:
                continue
            tree[v] = rng.choice(edges[v])
        # перевірка зв'язності дерева
        ok = True
        for v in tree:
            seen, u = {v}, v
            while u != last:
                u = tree.get(u)
                if u is None or u in seen:
                    ok = False
                    break
                seen.add(u)
            if not ok:
                break
        if not ok:
            continue
        # перемішати решту ребер, останнім лишивши ребро дерева
        out_edges = {}
        for v, lst in edges.items():
            lst = list(lst)
            if v in tree:
                lst.remove(tree[v])
                rng.shuffle(lst)
                lst.append(tree[v])
            else:
                rng.shuffle(lst)
            out_edges[v] = lst
        res, cur = [seq[0]], seq[0]
        try:
            for _ in range(n - 1):
                nxt = out_edges[cur].pop(0)
                res.append(nxt)
                cur = nxt
        except (IndexError, KeyError):
            continue
        if len(res) == n:
            return "".join(res)
    return shuffle_mono(seq, rng)


# ---------------------------------------------- 3. важкі: з підбором за ΔG
def mfe_circ(seq: str) -> float:
    if not HAS_VIENNA or "N" in seq or len(seq) < 20:
        return np.nan
    md = RNA.md(); md.circ = 1
    return RNA.fold_compound(seq, md).mfe()[1]


def shuffle_matched(seq: str, rng, n_try: int = 25, tol: float = 0.06) -> str:
    """
    Динуклеотидне перемішування з відбором за вільною енергією: з n_try варіантів
    беремо той, чия ΔG у кільці найближча до оригіналу. Такий негатив має
    ту саму довжину, той самий склад, ті самі частоти динуклеотидів і майже
    ту саму термодинамічну стабільність — відрізняється лише розташуванням
    мотивів і топологією укладки. НАЙВАЖЧИЙ з розумних негативів.
    """
    target = mfe_circ(seq)
    cands = [shuffle_dinuc(seq, rng) for _ in range(n_try)]
    if not np.isfinite(target):
        return cands[0]
    best, best_gap = cands[0], np.inf
    for c in cands:
        g = mfe_circ(c)
        if not np.isfinite(g):
            continue
        gap = abs(g - target) / max(abs(target), 1e-6)
        if gap < best_gap:
            best, best_gap = c, gap
        if gap < tol:
            break
    return best


STRATEGIES = {"mono": shuffle_mono, "dinuc": shuffle_dinuc, "matched": shuffle_matched}


def _one(args):
    strat, guid, seq, seed = args
    rng = np.random.default_rng(seed)
    return {"guid": f"NEG_{strat}_{guid}", "sequence": STRATEGIES[strat](seq, rng),
            "source_guid": guid, "strategy": strat, "label": 0}


def build_negatives(sequences, guids, mix=None, seed: int = 42, n_jobs: int = 1,
                    verbose: bool = True) -> pd.DataFrame:
    """
    mix — частки стратегій, напр. {"matched": .6, "dinuc": .3, "mono": .1}.
    Пропорція сама по собі є рішенням: більше matched → чесніший AUPRC,
    але повільніше (кожен matched-негатив це десятки згортань, ~0.4 с).

    n_jobs > 1 розпаралелює: саме matched і з'їдає весь час.
    """
    mix = mix or {"matched": 0.6, "dinuc": 0.3, "mono": 0.1}
    rng = np.random.default_rng(seed)
    names = list(mix); probs = np.array([mix[k] for k in names], float); probs /= probs.sum()

    jobs = []
    for i, (g, s) in enumerate(zip(guids, sequences)):
        strat = names[rng.choice(len(names), p=probs)]
        jobs.append((strat, g, to_rna(str(s)), seed + i))

    n_matched = sum(1 for j in jobs if j[0] == "matched")
    if verbose:
        est = n_matched * 0.44 / max(n_jobs, 1)
        print(f"  {len(jobs)} негативів, з них matched {n_matched} "
              f"(~{est/60:.1f} хв у {n_jobs} потік(ів))")

    rows = []
    if n_jobs == 1:
        for k, j in enumerate(jobs):
            rows.append(_one(j))
            if verbose and k and k % 100 == 0:
                print(f"    {k}/{len(jobs)}", flush=True)
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            for k, r in enumerate(ex.map(_one, jobs, chunksize=8)):
                rows.append(r)
                if verbose and k and k % 100 == 0:
                    print(f"    {k}/{len(jobs)}", flush=True)
    return pd.DataFrame(rows)


def composition_report(pos: pd.DataFrame, neg: pd.DataFrame) -> str:
    """Таблиця складу для warm-up deliverable."""
    lines = ["| набір | джерело | n | медіана довжини | медіана GC |",
             "|---|---|---|---|---|"]

    def row(label, src, df):
        if not len(df):
            return
        L = df["sequence"].str.len()
        gc = df["sequence"].str.upper().apply(
            lambda s: (s.count("G") + s.count("C")) / max(len(s), 1))
        lines.append(f"| {label} | {src} | {len(df)} | {L.median():.0f} | {gc.median():.3f} |")

    row("позитиви", "MPRA Yuria-Pharm (active)", pos[pos.get("label", 1) == 1])
    for s in sorted(neg["strategy"].unique()):
        row("негативи", f"shuffle: {s}", neg[neg["strategy"] == s])
    return "\n".join(lines)
