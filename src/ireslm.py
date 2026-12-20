"""
IRES-LM (Chu et al.) як готовий предиктор → ознаки для нашої моделі.

Це RNA-FM, довчена авторами на ~46 774 IRES-послідовностях, ансамблем із 10 фолдів.
Ми НЕ перенавчаємо її: беремо ймовірність IRES від кожного фолду і кладемо
колонками в LightGBM. Чужа робота на 46 тисячах послідовностей проти наших 1686.

Архітектура з Script/IRES_RNAFM.py того ж репозиторію:
    self.rnafm  — fm.pretrained.rna_fm_t12()
    self.fc     — Linear(embed_dim -> nodes)
    self.output — Linear(nodes -> 2)
    forward: представлення шару 12 → пулінг (bos або avg) → fc → ReLU → dropout → output

Чекпойнт збережено як state_dict обгортки DistributedDataParallel, тобто всі ключі
з префіксом "module.". Розміри голови зчитуються з самого файлу, нічого не вгадуємо.

Застереження для звіту: навчальна вибірка IRES-LM могла перетинатися з бенчмарком
організатора. Перевірити це ми не можемо, тож у розділі обмежень це треба назвати.
"""
from __future__ import annotations

import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd

REPR_LAYER = 12


def inspect_checkpoint(path: str) -> dict:
    """Що насправді лежить у файлі: префікс, розміри голови, кількість ключів backbone."""
    import torch
    sd = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(sd, dict):
        raise ValueError(f"{path}: очікував state_dict, отримав {type(sd)}")
    prefix = "module." if all(k.startswith("module.") for k in sd) else ""
    clean = {k[len(prefix):]: v for k, v in sd.items()} if prefix else sd
    bb = [k for k in clean if k.startswith("rnafm.")]
    if "fc.weight" not in clean or "output.weight" not in clean:
        raise ValueError(f"{path}: немає fc.weight / output.weight. "
                         f"Перші ключі: {list(clean)[:8]}")
    nodes, embed_dim = clean["fc.weight"].shape
    n_out = clean["output.weight"].shape[0]
    return {"prefix": prefix, "state": clean, "nodes": int(nodes),
            "embed_dim": int(embed_dim), "n_out": int(n_out), "n_backbone_keys": len(bb)}


def infer_backbone_args(state: dict) -> dict:
    """Параметри архітектури з форм тензорів самого чекпойнта, без припущень."""
    import re
    layers = sorted({int(m.group(1)) for k in state
                     if (m := re.match(r"rnafm\.layers\.(\d+)\.", k))})
    if not layers:
        raise ValueError(f"у чекпойнті немає ключів rnafm.layers.*; "
                         f"перші ключі: {list(state)[:8]}")
    emb = state["rnafm.embed_tokens.weight"]
    ffn = state[f"rnafm.layers.{layers[0]}.fc1.weight"]
    embed_dim = int(emb.shape[1])
    heads = 20 if embed_dim % 20 == 0 else (16 if embed_dim % 16 == 0 else 8)
    return {"arch": "roberta_large", "layers": len(layers), "embed_dim": embed_dim,
            "ffn_embed_dim": int(ffn.shape[0]), "attention_heads": heads,
            "max_positions": 1024, "final_bias": True,
            "emb_layer_norm_before": False, "token_dropout": True,
            "vocab_size": int(emb.shape[0])}


def build_backbone_offline(state: dict, verbose=True):
    """
    Порожній каркас RNA-FM БЕЗ мережі. Ваги все одно прийдуть із чекпойнта
    IRES-LM — він містить увесь backbone під ключами rnafm.*, тому качати
    оригінальні ваги не потрібно взагалі.
    """
    from argparse import Namespace
    import fm
    a = infer_backbone_args(state)
    alphabet = fm.Alphabet.from_architecture("roberta_large", "rna")
    if len(alphabet) != a["vocab_size"]:
        raise ValueError(f"словник алфавіту {len(alphabet)} не збігається з чекпойнтом "
                         f"{a['vocab_size']} — це не RNA-FM")
    model = fm.BioBertModel(Namespace(**{k: v for k, v in a.items() if k != "vocab_size"}),
                            alphabet)
    if verbose:
        print(f"  каркас зібрано офлайн: {a['layers']} шарів, embed_dim {a['embed_dim']}, "
              f"ffn {a['ffn_embed_dim']}, голів {a['attention_heads']}")
    return model, alphabet


def verify_backbone_load(model, state: dict) -> None:
    """
    Сувора перевірка. strict=False мовчки лишив би випадкові ваги, якби ключі
    не збіглися — саме те, чого не можна допустити.
    """
    want = {f"rnafm.{k}": tuple(v.shape) for k, v in model.rnafm.state_dict().items()}
    have = {k: tuple(v.shape) for k, v in state.items() if k.startswith("rnafm.")}
    missing = [k for k in want if k not in have]
    wrong = [k for k in want if k in have and have[k] != want[k]]
    if missing or wrong:
        raise RuntimeError(
            f"backbone НЕ завантажився правильно: немає {len(missing)} ключів, "
            f"{len(wrong)} з іншою формою.\n"
            f"  приклад відсутнього: {missing[:2]}\n  приклад розбіжності: {wrong[:2]}")
    extra = [k for k in have if k not in want]
    print(f"  backbone: збіглися всі {len(want)} ключів"
          + (f", зайвих у файлі {len(extra)}" if extra else ""))


def build_ireslm(torch, backbone, nodes: int, embed_dim: int, n_out: int = 2):
    nn = torch.nn

    class RNAFM_linear(nn.Module):
        def __init__(self):
            super().__init__()
            self.rnafm = backbone
            self.flatten = nn.Flatten()
            self.dropout3 = nn.Dropout(0.0)       # на інференсі вимкнений
            self.relu = nn.ReLU()
            self.fc = nn.Linear(embed_dim, nodes)
            self.output = nn.Linear(nodes, n_out)

        def forward(self, tokens, pad_idx, pool="bos"):
            out = self.rnafm(tokens, repr_layers=[REPR_LAYER])["representations"][REPR_LAYER]
            if pool == "bos":
                x = out[:, 0, :]                   # перший токен, як --bos_emb
            else:
                m = (tokens != pad_idx).unsqueeze(-1).to(out.dtype)
                x = (out * m).sum(1) / m.sum(1).clamp(min=1e-6)
            h = self.relu(self.fc(self.flatten(x)))
            return self.output(self.dropout3(h)), h

    return RNAFM_linear()


def find_checkpoints(folder: str, pattern: str = "IRES_RNAFM_best_model_fold*.pt") -> list[str]:
    files = sorted(glob.glob(os.path.join(folder, pattern)))
    if not files:
        raise FileNotFoundError(
            f"у {folder} немає файлів за шаблоном {pattern}.\n"
            f"Завантажте IRES_RNAFM_best_model_fold0..9.pt з папки Google Drive авторів.")
    return files


def score_sequences(sequences, guids, folder: str = "models/ireslm", pool: str = "bos",
                    max_len: int = 1024, batch: int = 4, device: str = "auto",
                    keep_hidden: int = 0, verbose: bool = True) -> pd.DataFrame:
    """
    Прогнати всі фолди IRES-LM. Повертає таблицю ознак:
        ireslm_p_mean   середня ймовірність IRES по фолдах
        ireslm_p_std    розбіжність між фолдами — міра невпевненості ансамблю
        ireslm_logit    середній логіт
        ireslm_p_min / _max
        ireslm_h00..    (опційно) приховане представлення голови, стиснуте PCA
    """
    import torch

    dev = torch.device("cuda" if (device == "auto" and torch.cuda.is_available())
                       else ("cpu" if device == "auto" else device))
    files = find_checkpoints(folder)
    if verbose:
        print(f"знайдено чекпойнтів: {len(files)}")

    meta = inspect_checkpoint(files[0])
    if verbose:
        print(f"  голова: embed_dim={meta['embed_dim']} nodes={meta['nodes']} "
              f"виходів={meta['n_out']}, ключів backbone {meta['n_backbone_keys']}, "
              f"префікс '{meta['prefix']}'")

    base, alphabet = build_backbone_offline(meta["state"], verbose)
    bc = alphabet.get_batch_converter()
    seqs = [str(s).upper().replace("T", "U")[:max_len] for s in sequences]

    probs, logits, hiddens = [], [], []
    for fi, path in enumerate(files):
        info = inspect_checkpoint(path)
        import copy
        model = build_ireslm(torch, copy.deepcopy(base), info["nodes"],
                             info["embed_dim"], info["n_out"])
        if fi == 0:
            verify_backbone_load(model, info["state"])
        missing, unexpected = model.load_state_dict(info["state"], strict=False)
        crit = [k for k in missing if k.startswith(("fc.", "output.", "rnafm."))]
        if crit:
            raise RuntimeError(f"{path}: не завантажилися ключі {crit[:5]}")
        model.eval().to(dev)

        pf, lf, hf = [], [], []
        with torch.no_grad():
            for s in range(0, len(seqs), batch):
                chunk = [(f"s{i}", seqs[i]) for i in range(s, min(s + batch, len(seqs)))]
                _, _, toks = bc(chunk)
                toks = toks[:, :max_len].to(dev)
                out, h = model(toks, alphabet.padding_idx, pool=pool)
                p = torch.softmax(out.float(), dim=-1)[:, -1]
                pf.append(p.cpu().numpy())
                lf.append((out[:, -1] - out[:, 0]).float().cpu().numpy())
                if keep_hidden:
                    hf.append(h.float().cpu().numpy())
        probs.append(np.concatenate(pf)); logits.append(np.concatenate(lf))
        if keep_hidden:
            hiddens.append(np.vstack(hf))
        if verbose:
            print(f"  фолд {fi}: середня p={probs[-1].mean():.3f}", flush=True)
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    P = np.vstack(probs)
    L = np.vstack(logits)
    out = pd.DataFrame({
        "ireslm_p_mean": P.mean(axis=0), "ireslm_p_std": P.std(axis=0),
        "ireslm_p_min": P.min(axis=0), "ireslm_p_max": P.max(axis=0),
        "ireslm_logit": L.mean(axis=0), "ireslm_logit_std": L.std(axis=0),
    }, index=pd.Index(guids, name="guid"))

    if keep_hidden and hiddens:
        from sklearn.decomposition import PCA
        H = np.mean(np.stack(hiddens), axis=0)
        k = min(keep_hidden, H.shape[1], len(H) - 1)
        Z = PCA(n_components=k, random_state=42).fit_transform(H)
        for j in range(k):
            out[f"ireslm_h{j:02d}"] = Z[:, j]
    return out.astype("float32")
