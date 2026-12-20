"""
Локальна копія скорингу організатора (KSE Winter Omics Hackathon 2026, IRES).

Єдине джерело правди для всіх рішень у проєкті. Усе, що оптимізуємо, —
оптимізуємо проти score_submission(), а не проти власних уявлень про якість.

Константи: Submission/scoring_leaflet.pdf
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

# --------------------------------------------------------------------------
R_LO = 0.1247  # підлога ассею: 15 % RSD при n=3 реплікатах, у log2-одиницях

CELLS: dict[str, dict] = {
    # cell  submission column   RMSE константного предиктора   середнє log2 активних
    "mtubes": {"col": "rel_mtubes", "R_hi": 0.4911, "kappa": 0.8518},
    "tcell":  {"col": "rel_tcell",  "R_hi": 0.6976, "kappa": 1.0658},
    "hepa":   {"col": "rel_hepa",   "R_hi": 0.3858, "kappa": 0.6422},
}

PAIRS = [("mtubes", "tcell"), ("mtubes", "hepa"), ("tcell", "hepa")]

PTS = {"block1": 7.0, "block2": 6.0, "block3": 5.0, "block4": 21.0}  # block1-3 — на тип клітин


def _clip01(x: float) -> float:
    if not np.isfinite(x):
        return 0.0
    return float(min(max(x, 0.0), 1.0))


def _log2(r: np.ndarray) -> np.ndarray:
    return np.log2(np.asarray(r, dtype=float))


# ----------------------------- окремі блоки -------------------------------
def block1_auprc(y_true_log2: np.ndarray, y_pred_ratio: np.ndarray) -> tuple[float, float]:
    """Точність виявлення IRES. Ранжування ВСІХ послідовностей поданим значенням."""
    active = (y_true_log2 > 0).astype(int)
    pi = active.mean()
    if pi in (0.0, 1.0):
        return 0.0, pi
    auprc = average_precision_score(active, y_pred_ratio)
    return _clip01((auprc - pi) / (1.0 - pi)), pi


def block2_rank(y_true_log2: np.ndarray, y_pred_log2: np.ndarray) -> float:
    """Spearman ЛИШЕ на істинних активних."""
    m = y_true_log2 > 0
    if m.sum() < 3 or np.ptp(y_pred_log2[m]) == 0 or np.ptp(y_true_log2[m]) == 0:
        return 0.0  # константний прогноз: кореляція не визначена
    rho = spearmanr(y_true_log2[m], y_pred_log2[m]).statistic
    return _clip01(rho)


def block3_rmse(y_true_log2: np.ndarray, y_pred_log2: np.ndarray, r_hi: float) -> tuple[float, float]:
    """log2 RMSE на істинних активних, нормований між підлогою ассею і константним предиктором."""
    m = y_true_log2 > 0
    if m.sum() == 0:
        return 0.0, np.nan
    rmse = float(np.sqrt(np.mean((y_true_log2[m] - y_pred_log2[m]) ** 2)))
    return _clip01((r_hi - rmse) / (r_hi - R_LO)), rmse


def block4_discrimination(true_log2: pd.DataFrame, pred_log2: pd.DataFrame) -> tuple[float, dict]:
    """
    Розрізнення типів клітин: Spearman різниці Δlog2 по трьох парах.
    Рядки з пропуском в одному з двох типів клітин у парі не враховуються.
    """
    per_pair = {}
    for a, b in PAIRS:
        d_true = true_log2[a] - true_log2[b]
        d_pred = pred_log2[a] - pred_log2[b]
        m = d_true.notna() & d_pred.notna()
        ok = m.sum() >= 3 and np.ptp(d_true[m]) > 0 and np.ptp(d_pred[m]) > 0
        per_pair[f"{a}-{b}"] = float(spearmanr(d_true[m], d_pred[m]).statistic) if ok else np.nan
    vals = [v for v in per_pair.values() if np.isfinite(v)]
    return _clip01(float(np.mean(vals)) if vals else 0.0), per_pair


# ----------------------------- повний скоринг -----------------------------
def score_submission(truth: pd.DataFrame, pred: pd.DataFrame, verbose: bool = True) -> dict:
    """
    truth, pred: DataFrame з індексом guid і колонками rel_mtubes / rel_tcell / rel_hepa
                 (відношення, не логарифми). У truth допускається NaN там, де не вимірювали.
    Повертає розклад балів. Максимум автоматичної частини — 75.
    """
    pred = pred.reindex(truth.index)
    validate_predictions(pred)

    t_log2 = pd.DataFrame({c: _log2(truth[v["col"]]) for c, v in CELLS.items()}, index=truth.index)
    p_log2 = pd.DataFrame({c: _log2(pred[v["col"]]) for c, v in CELLS.items()}, index=pred.index)

    out: dict = {"per_cell": {}}
    tot1 = tot2 = tot3 = 0.0

    for cell, cfg in CELLS.items():
        m = t_log2[cell].notna()
        yt, yl, pr = t_log2[cell][m].to_numpy(), p_log2[cell][m].to_numpy(), pred[cfg["col"]][m].to_numpy()

        f1, pi = block1_auprc(yt, pr)
        f2 = block2_rank(yt, yl)
        f3, rmse = block3_rmse(yt, yl, cfg["R_hi"])

        tot1 += PTS["block1"] * f1
        tot2 += PTS["block2"] * f2
        tot3 += PTS["block3"] * f3
        out["per_cell"][cell] = {
            "n": int(m.sum()), "pi_active": round(pi, 4), "rmse_log2": round(rmse, 4),
            "block1": round(PTS["block1"] * f1, 3),
            "block2": round(PTS["block2"] * f2, 3),
            "block3": round(PTS["block3"] * f3, 3),
        }

    f4, pairs = block4_discrimination(t_log2, p_log2)
    out.update({
        "block1_auprc": round(tot1, 3),
        "block2_rank": round(tot2, 3),
        "block3_magnitude": round(tot3, 3),
        "block4_celltype": round(PTS["block4"] * f4, 3),
        "block4_per_pair": {k: (round(v, 4) if np.isfinite(v) else None) for k, v in pairs.items()},
    })
    out["total_automatic"] = round(tot1 + tot2 + tot3 + out["block4_celltype"], 3)

    if verbose:
        print(f"  блок 1  AUPRC            {out['block1_auprc']:6.2f} / 21")
        print(f"  блок 2  Spearman         {out['block2_rank']:6.2f} / 18")
        print(f"  блок 3  RMSE             {out['block3_magnitude']:6.2f} / 15", end="")
        det = "  ".join(
            f"{c}: {out['per_cell'][c]['rmse_log2']:.3f} проти стелі {CELLS[c]['R_hi']:.3f}"
            for c in CELLS)
        print(f"   [{det}]")
        print(f"  блок 4  типи клітин      {out['block4_celltype']:6.2f} / 21   {out['block4_per_pair']}")
        print(f"  ──────────────────────────────────")
        print(f"  РАЗОМ (автоматично)      {out['total_automatic']:6.2f} / 75")
    return out


def validate_predictions(pred: pd.DataFrame) -> None:
    """Вимога організатора: відношення, скінченні, строго додатні. Один NaN обнуляє сабміт."""
    for cfg in CELLS.values():
        col = cfg["col"]
        if col not in pred.columns:
            raise ValueError(f"немає колонки {col}")
        v = pred[col].to_numpy(dtype=float)
        if not np.isfinite(v).all():
            raise ValueError(f"{col}: є NaN або inf ({(~np.isfinite(v)).sum()} шт.)")
        if (v <= 0).any():
            raise ValueError(f"{col}: є недодатні значення ({(v <= 0).sum()} шт.)")


def to_submission(pred_log2: pd.DataFrame, clip: tuple[float, float] = (-12.0, 12.0)) -> pd.DataFrame:
    """
    log2-прогнози → формат сабміту (відношення, не логарифми).

    Кліп потрібен, щоб не отримати inf, але має бути ШИРОКИМ. У прикладі
    організатора є значення 0.01482 — це log2 = -6.08. Вузький кліп [-6, +6]
    обрізав би такі прогнози і, що гірше, зліпив би їх в одне значення на дні:
    блок 1 ранжує саме за поданим числом, а група однакових значень псує ранг.
    2^-12 = 0.000244, 2^12 = 4096 — з запасом і без inf.
    """
    out = pd.DataFrame(index=pred_log2.index)
    for cell, cfg in CELLS.items():
        out[cfg["col"]] = np.power(2.0, np.clip(pred_log2[cell].to_numpy(dtype=float), *clip))
    validate_predictions(out)
    return out


def calibrate_to_kappa(pred_log2: pd.DataFrame, alpha: dict[str, float]) -> pd.DataFrame:
    """
    ŷ ← κ_c + α·(ŷ − κ_c).  Монотонне перетворення: блоки 1, 2 і 4 НЕ змінюються,
    блок 3 покращується. α підбирати на CV окремо для кожного типу клітин.
    """
    out = pred_log2.copy()
    for cell, cfg in CELLS.items():
        k = cfg["kappa"]
        out[cell] = k + alpha[cell] * (out[cell] - k)
    return out
