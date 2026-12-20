"""
Довчання RNA-FM із двома головами. Через офіційний пакет rna-fm, без transformers.

Архітектура та сама, що й у бустингу:  y_c = m + d_c
    head_m — спільна сила IRES        (блоки 1-3)
    head_d — відхилення по клітинах   (блок 4, 21 бал), із відніманням середнього

Втрати зібрані ПІД ФОРМУЛУ скорингу, а не "взагалі":
    masked MSE            — значення, там де вимірювали
    MSE на парних різницях — блок 4
    ранг по ВСІХ виміряних — блок 1 (AUPRC по всіх послідовностях)
    ранг ТІЛЬКИ по активних — блок 2 (Spearman серед істинно активних)

Виправлено проти першої версії:
  * фінальна модель навчається на ВСІХ даних, а не береться з останнього фолду
  * ранговий штраф рахується окремо для кожного типу клітин, а не по середньому
  * остання неповна група градієнтів нормується на свій фактичний розмір
  * перевіряється, що унікальних кластерів вистачає на задану кількість фолдів
"""
from __future__ import annotations

import gc
import math
from pathlib import Path

import numpy as np
import pandas as pd

CELL_ORDER = ["mtubes", "tcell", "hepa"]
EMBED_DIM = 640  # rna_fm_t12
REPR_LAYER = 12


def load_rnafm(weights: str | None = None):
    """
    weights — шлях до RNA-FM_pretrained.pth. Якщо не вказано, пакет піде качати
    з зашитого адреса proj.cse.cuhk.edu.hk, який зараз віддає 403.
    Офіційне дзеркало тих самих авторів: huggingface.co/cuhkaih/rnafm
    """
    import fm
    if weights:
        import os
        if not os.path.exists(weights):
            raise FileNotFoundError(
                f"немає файлу ваг {weights}. Завантажте RNA-FM_pretrained.pth з "
                f"https://huggingface.co/cuhkaih/rnafm/tree/main")
        model, alphabet = fm.pretrained.rna_fm_t12(model_location=weights)
    else:
        model, alphabet = fm.pretrained.rna_fm_t12()
    return model, alphabet, alphabet.get_batch_converter()


def weights_look_trained(model, verbose=True) -> bool:
    """Випадкова ініціалізація дає рівну дисперсію по шарах і дрібні максимуми."""
    stats = [(float(p.detach().std()), float(p.detach().abs().max()))
             for _, p in model.named_parameters() if p.dim() == 2 and p.numel() > 10000]
    if len(stats) < 5:
        return True
    stds = np.array([s for s, _ in stats])
    spread = float(stds.max() / max(stds.min(), 1e-9))
    maxabs = max(m for _, m in stats)
    ok = spread > 3.0 or maxabs > 1.0
    if verbose:
        print(f"  ваги: розкид std {spread:.1f}x, макс |w| {maxabs:.2f} → "
              f"{'навчені' if ok else 'ВИПАДКОВІ'}")
    return ok


def pick_amp(torch, dev):
    if dev.type != "cuda":
        return False, None
    if torch.cuda.is_bf16_supported():
        return True, torch.bfloat16
    return True, torch.float16


def masked_mean_pool(h, mask):
    m = mask.unsqueeze(-1).to(h.dtype)
    return (h * m).sum(1) / m.sum(1).clamp(min=1e-6)


def build_model(torch, backbone, embed_dim=EMBED_DIM):
    nn = torch.nn

    class TwoHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = backbone
            self.drop = nn.Dropout(0.1)
            self.head_m = nn.Sequential(nn.Linear(embed_dim, 128), nn.GELU(), nn.Linear(128, 1))
            self.head_d = nn.Sequential(nn.Linear(embed_dim, 64), nn.GELU(), nn.Linear(64, 3))

        def forward(self, tokens, pad_idx):
            out = self.backbone(tokens, repr_layers=[REPR_LAYER])["representations"][REPR_LAYER]
            mask = (tokens != pad_idx)
            p = self.drop(masked_mean_pool(out, mask))
            m = self.head_m(p)
            d = self.head_d(p)
            d = d - d.mean(dim=1, keepdim=True)      # сума відхилень = 0
            return m + d, m.squeeze(-1), d

    return TwoHead()


def _rank_term(torch, pred_c, y_c, keep):
    """Парний марджин-штраф на підмножині keep. Відповідає Spearman краще за MSE."""
    idx = torch.nonzero(keep, as_tuple=False).squeeze(-1)
    if idx.numel() < 2:
        return pred_c.new_zeros(())
    i, j = torch.triu_indices(idx.numel(), idx.numel(), offset=1, device=pred_c.device)
    a, b = idx[i], idx[j]
    sgn = torch.sign(y_c[a] - y_c[b])
    sel = sgn != 0
    if not bool(sel.any()):
        return pred_c.new_zeros(())
    return torch.nn.functional.relu(
        0.1 - sgn[sel] * (pred_c[a][sel] - pred_c[b][sel])).mean()


def compute_loss(torch, pred, y, mask, w_delta=1.0, w_rank_all=0.3, w_rank_act=0.3):
    mse = ((pred - y) ** 2 * mask).sum() / mask.sum().clamp(min=1)

    delta = pred.new_zeros(())
    for a, b in [(0, 1), (0, 2), (1, 2)]:
        mm = mask[:, a] * mask[:, b]
        if mm.sum() > 0:
            dt = (y[:, a] - y[:, b]) * mm
            dp = (pred[:, a] - pred[:, b]) * mm
            delta = delta + ((dp - dt) ** 2).sum() / mm.sum().clamp(min=1)
    delta = delta / 3.0

    rank_all = pred.new_zeros(())
    rank_act = pred.new_zeros(())
    for c in range(3):
        meas = mask[:, c] > 0
        rank_all = rank_all + _rank_term(torch, pred[:, c], y[:, c], meas)
        rank_act = rank_act + _rank_term(torch, pred[:, c], y[:, c], meas & (y[:, c] > 0))
    rank_all, rank_act = rank_all / 3.0, rank_act / 3.0

    loss = mse + w_delta * delta + w_rank_all * rank_all + w_rank_act * rank_act
    parts = {"mse": float(mse.detach()), "delta": float(delta.detach()),
             "rank_all": float(rank_all.detach()), "rank_act": float(rank_act.detach())}
    return loss, parts


def _encode(bc, seqs, alphabet, max_len, torch):
    pairs = [(f"s{i}", s[:max_len]) for i, s in enumerate(seqs)]
    _, _, toks = bc(pairs)
    return toks


def freeze_lower(model, n_frozen: int, verbose=True):
    """
    Заморозити ембединги і перші n_frozen шарів backbone.

    Дві причини. Пам'ять: заморожені параметри не тримають градієнтів і станів
    оптимізатора, це приблизно втричі менше VRAM на кожен заморожений шар.
    Якість: 1686 прикладів — мало для повного довчання 100M параметрів,
    часткове довчання зазвичай узагальнює краще.
    """
    if n_frozen <= 0:
        return 0
    frozen = 0
    for name, p in model.backbone.named_parameters():
        low = ("embed" in name) or any(f"layers.{i}." in name for i in range(n_frozen))
        if low:
            p.requires_grad_(False)
            frozen += p.numel()
    if verbose:
        tot = sum(p.numel() for p in model.backbone.parameters())
        print(f"  заморожено {frozen/1e6:.0f}M з {tot/1e6:.0f}M параметрів backbone "
              f"(перші {n_frozen} шарів)")
    return frozen


def _train_one(torch, seqs, y_np, mask_np, tr_idx, alphabet, bc, backbone_factory,
               epochs, batch, accum, lr, head_lr, max_len, dev, amp, amp_dtype,
               freeze=0, verbose=True, tag=""):
    model = build_model(torch, backbone_factory()).to(dev)
    freeze_lower(model, freeze, verbose and tag.startswith("ф1"))
    trainable = [p for p in model.backbone.parameters() if p.requires_grad]
    groups_opt = [{"params": list(model.head_m.parameters()) +
                             list(model.head_d.parameters()), "lr": head_lr}]
    if trainable:
        groups_opt.insert(0, {"params": trainable, "lr": lr})
    opt = torch.optim.AdamW(groups_opt, weight_decay=0.01)

    n_batches = math.ceil(len(tr_idx) / batch)
    steps = max(1, math.ceil(n_batches / accum)) * epochs
    warm = max(1, int(0.1 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: s / warm if s < warm else max(0.0, (steps - s) / max(steps - warm, 1)))
    # LambdaLR із однією функцією застосовує її до всіх груп — це те, що треба
    scaler = torch.amp.GradScaler("cuda", enabled=(amp and amp_dtype == torch.float16))
    pad = alphabet.padding_idx

    for ep in range(epochs):
        model.train()
        order = np.random.permutation(tr_idx)
        opt.zero_grad(set_to_none=True)
        group, parts = [], {}
        for s in range(0, len(order), batch):
            group.append(order[s:s + batch])
            is_last = s + batch >= len(order)
            if len(group) < accum and not is_last:
                continue
            k = len(group)                      # фактичний розмір групи накопичення
            for idx in group:
                toks = _encode(bc, [seqs[i] for i in idx], alphabet, max_len, torch).to(dev)
                yy = torch.tensor(y_np[idx], device=dev)
                mm = torch.tensor(mask_np[idx], device=dev)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp):
                    pred, _, _ = model(toks, pad)
                    loss, parts = compute_loss(torch, pred.float(), yy, mm)
                scaler.scale(loss / k).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
            sched.step()
            group = []
        if verbose:
            print(f"    {tag}епоха {ep+1}/{epochs}  mse={parts.get('mse',0):.3f} "
                  f"delta={parts.get('delta',0):.3f} rank_act={parts.get('rank_act',0):.3f}",
                  flush=True)
    return model


def _predict(torch, model, seqs, idx, alphabet, bc, max_len, batch, dev, amp, amp_dtype):
    out = np.zeros((len(idx), 3), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for s in range(0, len(idx), batch):
            part = idx[s:s + batch]
            toks = _encode(bc, [seqs[i] for i in part], alphabet, max_len, torch).to(dev)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp):
                pred, _, _ = model(toks, alphabet.padding_idx)
            out[s:s + len(part)] = pred.float().cpu().numpy()
    return out


def finetune(sequences, guids, y: pd.DataFrame, groups, epochs=6, batch=4, accum=4,
             lr=2e-5, head_lr=1e-3, max_len=512, device="auto", n_splits=5, seed=42,
             out_dir="models/lm_rnafm", train_final=True, weights=None, freeze=0,
             verbose=True):
    import torch
    from sklearn.model_selection import GroupKFold

    torch.manual_seed(seed); np.random.seed(seed)
    dev = torch.device("cuda" if (device == "auto" and torch.cuda.is_available())
                       else ("cpu" if device == "auto" else device))
    amp, amp_dtype = pick_amp(torch, dev)
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    groups = np.asarray(groups)
    n_groups = len(np.unique(groups))
    if n_groups < n_splits:
        raise ValueError(f"унікальних кластерів {n_groups}, а фолдів {n_splits} — зменш --folds")

    base_model, alphabet, bc = load_rnafm(weights)
    if not weights_look_trained(base_model, verbose):
        raise RuntimeError("ваги RNA-FM схожі на випадкові — зупиняюсь")
    import copy
    # копія в пам'яті, а не повторне завантаження з мережі на кожен фолд
    def backbone_factory():
        return copy.deepcopy(base_model)

    seqs = [str(s).upper().replace("T", "U") for s in sequences]
    y_np = y[CELL_ORDER].to_numpy(dtype=np.float32)
    mask_np = np.isfinite(y_np).astype(np.float32)
    y_np = np.nan_to_num(y_np)
    oof = np.full_like(y_np, np.nan)

    print(f"пристрій {dev}, amp={amp} ({amp_dtype}), {len(seqs)} послідовностей, "
          f"{n_groups} кластерів", flush=True)

    for fi, (tr, te) in enumerate(GroupKFold(n_splits=n_splits).split(seqs, groups=groups), 1):
        if verbose:
            print(f"  фолд {fi}/{n_splits}  train={len(tr)} test={len(te)}", flush=True)
        model = _train_one(torch, seqs, y_np, mask_np, tr, alphabet, bc, backbone_factory,
                           epochs, batch, accum, lr, head_lr, max_len, dev, amp, amp_dtype,
                           freeze, verbose, tag=f"ф{fi} ")
        oof[te] = _predict(torch, model, seqs, te, alphabet, bc, max_len, batch,
                           dev, amp, amp_dtype)
        del model; gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    oof_df = pd.DataFrame(oof, index=pd.Index(guids, name="guid"), columns=CELL_ORDER)
    oof_df.to_csv(Path(out_dir) / "oof_lm.csv")

    ckpt = None
    if train_final:
        print("\nфінальна модель на ВСІХ даних (не чекпойнт останнього фолду)", flush=True)
        final = _train_one(torch, seqs, y_np, mask_np, np.arange(len(seqs)), alphabet, bc,
                           backbone_factory, epochs, batch, accum, lr, head_lr, max_len,
                           dev, amp, amp_dtype, freeze, verbose, tag="фінал ")
        ckpt = str(Path(out_dir) / "final.pt")
        torch.save({"state": final.state_dict(), "max_len": max_len,
                    "cells": CELL_ORDER, "backbone": "rna_fm_t12"}, ckpt)
    return oof_df, ckpt
