"""
RNA-мовна модель: заморожені ембединги і довчання з двома головами.

РЕКОМЕНДОВАНИЙ ПОРЯДОК (він відповідає на питання «чи варта LM зусиль» за пів години):
  1. embed()    — заморожені ембединги в LightGBM. Пів години, нульовий ризик.
  2. finetune() — тільки якщо крок 1 дав приріст. Інакше ви зекономили чотири години.

Пам'ять. RTX 4050 Laptop — 6 ГБ. Під неї:
  multimolecule/rnafm   ~100M  довчання batch 8, len 512, bf16  → влазить із запасом
  multimolecule/rinalmo ~650M  ТІЛЬКИ заморожені ембединги або LoRA
LAMAR (80M, претрейн на 1569 вірусах) — найближчий до домену, але вимагає свого
репозиторію; підключається тим самим --backbone, якщо є локальна копія.
"""
from __future__ import annotations

import gc
import math
from pathlib import Path

import numpy as np
import pandas as pd

CELL_ORDER = ["mtubes", "tcell", "hepa"]


# --------------------------------------------------------------- допоміжне
def _torch():
    import torch
    return torch


def pick_device(prefer: str = "auto"):
    torch = _torch()
    if prefer != "auto":
        return torch.device(prefer)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_backbone(name: str = "multimolecule/rnafm"):
    """multimolecule реєструє свої класи в transformers при імпорті."""
    try:
        import multimolecule  # noqa: F401  (потрібен саме побічний ефект реєстрації)
    except ImportError:
        pass
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
    mdl = AutoModel.from_pretrained(name, trust_remote_code=True)
    return tok, mdl


def _encode(tok, seqs, max_len):
    return tok(list(seqs), return_tensors="pt", padding=True,
               truncation=True, max_length=max_len)


def masked_mean(hidden, mask):
    m = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * m).sum(1) / m.sum(1).clamp(min=1e-6)


# ------------------------------------------------------- 1. ембединги (CPU ok)
def embed(sequences, guids, backbone="multimolecule/rnafm", max_len=512,
          batch=8, device="auto", n_components=32, pca=None, verbose=True):
    """
    Заморожені ембединги → PCA → колонки ознак. Нічого не навчається.
    Повертає (DataFrame, fitted_pca). PCA треба зберегти: на бенчмарку
    має застосуватися ТА САМА трансформація, інакше колонки не зіставні.
    """
    torch = _torch()
    dev = pick_device(device)
    tok, mdl = load_backbone(backbone)
    mdl.eval().to(dev)

    vecs = []
    with torch.no_grad():
        for i in range(0, len(sequences), batch):
            chunk = [str(s).upper().replace("T", "U") for s in sequences[i:i + batch]]
            enc = {k: v.to(dev) for k, v in _encode(tok, chunk, max_len).items()}
            out = mdl(**enc)
            h = out.last_hidden_state
            vecs.append(masked_mean(h, enc["attention_mask"]).float().cpu().numpy())
            if verbose and (i // batch) % 25 == 0:
                print(f"    {i}/{len(sequences)}")
    E = np.vstack(vecs)
    del mdl; gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    from sklearn.decomposition import PCA
    if pca is None:
        k = min(n_components, E.shape[1], max(E.shape[0] - 1, 1))
        pca = PCA(n_components=k, random_state=42).fit(E)
    P = pca.transform(E)
    cols = [f"lm{j:02d}" for j in range(P.shape[1])]
    df = pd.DataFrame(P, index=pd.Index(guids, name="guid"), columns=cols).astype("float32")
    return df, pca


# ------------------------------------------------- 2. довчання з двома головами
def _build_head(torch, hidden):
    nn = torch.nn

    class TwoHead(nn.Module):
        """
        Та сама архітектура, що й у бустингу: y_c = m + d_c.
        head_m  — спільна сила IRES (блоки 1-3)
        head_d  — відхилення по типах клітин, із відніманням середнього (блок 4)
        """
        def __init__(self, backbone, h):
            super().__init__()
            self.backbone = backbone
            self.drop = nn.Dropout(0.1)
            self.head_m = nn.Sequential(nn.Linear(h, 128), nn.GELU(), nn.Linear(128, 1))
            self.head_d = nn.Sequential(nn.Linear(h, 64), nn.GELU(), nn.Linear(64, 3))

        def forward(self, input_ids, attention_mask, **kw):
            hs = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            p = self.drop(masked_mean(hs, attention_mask))
            m = self.head_m(p)                     # (B,1)
            d = self.head_d(p)                     # (B,3)
            d = d - d.mean(dim=1, keepdim=True)    # сума відхилень = 0, як у розкладі
            return m + d, m.squeeze(-1), d
    return TwoHead


def _loss(torch, pred, m_hat, d_hat, y, mask, w_delta=1.0, w_rank=0.3):
    """
    Три доданки:
      MSE на виміряних значеннях (пропуски просто маскуються — не заповнюються середнім)
      MSE на ПАРНИХ різницях  → прямо оптимізує блок 4 (21 бал)
      парний ранговий штраф на m → працює на блоки 1 і 2 (ранг, а не значення)
    """
    F = torch.nn.functional
    mse = ((pred - y) ** 2 * mask).sum() / mask.sum().clamp(min=1)

    dl = pred.new_zeros(())
    for a, b in [(0, 1), (0, 2), (1, 2)]:
        mm = mask[:, a] * mask[:, b]
        if mm.sum() > 0:
            dt = (y[:, a] - y[:, b]) * mm
            dp = (pred[:, a] - pred[:, b]) * mm
            dl = dl + ((dp - dt) ** 2).sum() / mm.sum().clamp(min=1)
    dl = dl / 3.0

    rank = pred.new_zeros(())
    if m_hat.numel() > 1:
        ym = (y * mask).sum(1) / mask.sum(1).clamp(min=1)
        i, j = torch.triu_indices(len(ym), len(ym), offset=1, device=ym.device)
        sgn = torch.sign(ym[i] - ym[j])
        keep = sgn != 0
        if keep.any():
            rank = F.relu(0.1 - sgn[keep] * (m_hat[i][keep] - m_hat[j][keep])).mean()

    return mse + w_delta * dl + w_rank * rank, {"mse": float(mse.detach()), "delta": float(dl.detach()), "rank": float(rank.detach())}


def finetune(sequences, guids, y: pd.DataFrame, groups, backbone="multimolecule/rnafm",
             epochs=6, batch=8, accum=2, lr=2e-5, head_lr=1e-3, max_len=512,
             device="auto", n_splits=5, seed=42, out_dir="models/lm", verbose=True):
    """
    GroupKFold по cluster, out-of-fold прогнози в log2 — їх потім зливаємо з бустингом.
    Повертає (oof DataFrame, шлях до фінальної моделі).
    """
    torch = _torch()
    from sklearn.model_selection import GroupKFold
    torch.manual_seed(seed); np.random.seed(seed)
    dev = pick_device(device)
    amp = dev.type == "cuda"
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    y_np = y[CELL_ORDER].to_numpy(dtype=np.float32)
    mask_np = np.isfinite(y_np).astype(np.float32)
    y_np = np.nan_to_num(y_np)
    seqs = [str(s).upper().replace("T", "U") for s in sequences]
    oof = np.full_like(y_np, np.nan)

    folds = list(GroupKFold(n_splits=n_splits).split(seqs, groups=np.asarray(groups)))
    for fi, (tr, te) in enumerate(folds, 1):
        if verbose:
            print(f"  фолд {fi}/{n_splits}  train={len(tr)} test={len(te)}")
        tok, bb = load_backbone(backbone)
        model = _build_head(torch, bb.config.hidden_size)(bb, bb.config.hidden_size).to(dev)
        opt = torch.optim.AdamW([
            {"params": model.backbone.parameters(), "lr": lr},
            {"params": list(model.head_m.parameters()) + list(model.head_d.parameters()), "lr": head_lr},
        ], weight_decay=0.01)
        # точний підрахунок кроків оптимізатора: інакше планувальник падає в кінці
        n_batches = math.ceil(len(tr) / batch)
        steps_per_epoch = max(1, math.ceil(n_batches / accum))
        steps = steps_per_epoch * epochs
        warm = max(1, int(0.1 * steps))

        def lr_at(step):                      # лінійний розігрів, далі лінійне згасання
            if step < warm:
                return step / warm
            return max(0.0, (steps - step) / max(steps - warm, 1))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
        scaler = torch.amp.GradScaler("cuda", enabled=amp)

        for ep in range(epochs):
            model.train()
            order = np.random.permutation(tr)
            opt.zero_grad(set_to_none=True)
            pending = False
            for bi, s in enumerate(range(0, len(order), batch)):
                idx = order[s:s + batch]
                enc = {k: v.to(dev) for k, v in _encode(tok, [seqs[i] for i in idx], max_len).items()}
                yy = torch.tensor(y_np[idx], device=dev)
                mm = torch.tensor(mask_np[idx], device=dev)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                    pred, m_hat, d_hat = model(**enc)
                    loss, parts = _loss(torch, pred.float(), m_hat.float(), d_hat.float(), yy, mm)
                scaler.scale(loss / accum).backward()
                pending = True
                if (bi + 1) % accum == 0:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
                    sched.step(); pending = False
            if pending:                       # добрати залишок, інакше частина епохи не вчиться
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
                sched.step()
            if verbose:
                print(f"    епоха {ep+1}/{epochs}  mse={parts['mse']:.3f} "
                      f"delta={parts['delta']:.3f} rank={parts['rank']:.3f}")

        model.eval()
        with torch.no_grad():
            for s in range(0, len(te), batch):
                idx = te[s:s + batch]
                enc = {k: v.to(dev) for k, v in _encode(tok, [seqs[i] for i in idx], max_len).items()}
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                    pred, _, _ = model(**enc)
                oof[idx] = pred.float().cpu().numpy()
        if fi == n_splits:
            torch.save({"state": model.state_dict(), "backbone": backbone,
                        "max_len": max_len, "cells": CELL_ORDER}, Path(out_dir) / "lm_last_fold.pt")
        del model, bb; gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    oof_df = pd.DataFrame(oof, index=pd.Index(guids, name="guid"), columns=CELL_ORDER)
    oof_df.to_csv(Path(out_dir) / "oof_lm.csv")
    return oof_df, str(Path(out_dir) / "lm_last_fold.pt")
