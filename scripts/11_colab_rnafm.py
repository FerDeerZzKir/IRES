#!/usr/bin/env python3
"""
Крок 11. Ембединги RNA-FM через ОФІЦІЙНИЙ пакет rna-fm. Для Google Colab.

Чому не multimolecule. Той ланцюг залежностей (multimolecule -> danling -> torch,
плюс внутрішні модулі transformers) не сходиться: версії тягнуть одна одну по колу.
Пакет rna-fm від авторів моделі самодостатній — ані transformers, ані multimolecule
не потрібні взагалі.

ВАЖЛИВО. Скрипт перевіряє, що ваги СПРАВДІ завантажені. У попередній спробі
multimolecule мовчки ініціалізував модель випадковими вагами: ембединги виходили
шумом, і будь-який вимір на них був би самообманом.

У Colab:
    !pip install -q rna-fm
    !python scripts/11_colab_rnafm.py --jobs 2
    !python scripts/02_train_cv.py --negatives data/interim/negatives.csv \\
            --lm-embeddings data/processed/lm_embeddings.csv.gz
"""
import argparse, os, pickle, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pandas as pd

from features import save_table
from paths import find_train, sniff_sep


def check_weights_real(model, verbose=True) -> bool:
    """
    Випадково ініціалізований трансформер має ваги, розподілені майже ідеально
    нормально з однаковою дисперсією по шарах. Навчений — ні: дисперсія гуляє
    між шарами, з'являються великі окремі значення. Груба, але дієва перевірка.
    """
    stats = []
    for name, p in model.named_parameters():
        if p.dim() == 2 and p.numel() > 10000:
            stats.append((name, float(p.detach().std()), float(p.detach().abs().max())))
    if len(stats) < 5:
        return True
    stds = np.array([s for _, s, _ in stats])
    spread = float(stds.max() / max(stds.min(), 1e-9))
    maxabs = max(m for _, _, m in stats)
    ok = spread > 3.0 or maxabs > 1.0
    if verbose:
        print(f"  перевірка ваг: розкид std між шарами {spread:.1f}x, макс |w| {maxabs:.2f}")
        print(f"  вердикт: {'ваги навчені' if ok else 'ПОХОЖЕ НА ВИПАДКОВУ ІНІЦІАЛІЗАЦІЮ'}")
    return ok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", default=None)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--max-len", type=int, default=1022)
    p.add_argument("--components", type=int, default=32)
    p.add_argument("--out", default="data/processed/lm_embeddings.csv.gz")
    p.add_argument("--weights", default=None,
                   help="шлях до RNA-FM_pretrained.pth (див. README: hf.co/cuhkaih/rnafm)")
    a = p.parse_args()

    import torch
    import fm

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"пристрій: {dev}" + (f"  ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else ""))

    if a.weights:
        if not os.path.exists(a.weights):
            raise SystemExit(f"немає файлу ваг {a.weights}\n"
                             f"завантажте RNA-FM_pretrained.pth з "
                             f"https://huggingface.co/cuhkaih/rnafm/tree/main")
        print(f"ваги з файлу: {a.weights}", flush=True)
        model, alphabet = fm.pretrained.rna_fm_t12(model_location=a.weights)
    else:
        print("завантаження RNA-FM з мережі (зашитий адрес зараз віддає 403 —"
              " краще вказати --weights)…", flush=True)
        model, alphabet = fm.pretrained.rna_fm_t12()
    bc = alphabet.get_batch_converter()
    model.eval().to(dev)
    if not check_weights_real(model):
        raise SystemExit("ваги схожі на випадкові — зупиняюсь, інакше міряли б шум")

    src = find_train(a.train)
    df = pd.read_csv(src, sep=sniff_sep(src))
    seqs = [str(s).upper().replace("T", "U")[: a.max_len] for s in df["sequence"]]
    guids = df["guid"].tolist()
    print(f"{len(seqs)} послідовностей, медіана довжини {int(np.median([len(s) for s in seqs]))}")

    vecs = []
    with torch.no_grad():
        for i in range(0, len(seqs), a.batch):
            chunk = [(guids[j], seqs[j]) for j in range(i, min(i + a.batch, len(seqs)))]
            _, _, toks = bc(chunk)
            toks = toks.to(dev)
            out = model(toks, repr_layers=[12])["representations"][12]
            mask = (toks != alphabet.padding_idx).unsqueeze(-1).to(out.dtype)
            pooled = (out * mask).sum(1) / mask.sum(1).clamp(min=1)
            vecs.append(pooled.float().cpu().numpy())
            if (i // a.batch) % 25 == 0:
                print(f"    {i}/{len(seqs)}", flush=True)
    E = np.vstack(vecs)
    print(f"ембединги: {E.shape}")

    # контроль змістовності: ембединги мають РОЗРІЗНЯТИ послідовності
    from scipy.spatial.distance import pdist
    d = pdist(E[: min(200, len(E))], "cosine")
    print(f"  косинусна відстань між послідовностями: медіана {np.median(d):.4f}, "
          f"розкид {d.std():.4f}")
    if np.median(d) < 1e-3:
        raise SystemExit("ембединги майже однакові — модель не розрізняє послідовності")

    from sklearn.decomposition import PCA
    k = min(a.components, E.shape[1], len(E) - 1)
    pca = PCA(n_components=k, random_state=42).fit(E)
    P = pca.transform(E)
    print(f"  PCA {k} компонент пояснює {pca.explained_variance_ratio_.sum()*100:.1f} % дисперсії")

    out = pd.DataFrame(P, index=pd.Index(guids, name="guid"),
                       columns=[f"lm{j:02d}" for j in range(k)]).astype("float32")
    save_table(out, a.out)
    os.makedirs("models", exist_ok=True)
    pickle.dump({"pca": pca, "backbone": "rna-fm/rna_fm_t12", "max_len": a.max_len,
                 "kind": "rnafm"}, open("models/lm_embed.pkl", "wb"))
    print(f"\nзаписано {out.shape} → {a.out}")
    print("PCA збережено: models/lm_embed.pkl")
    print("\nдалі:  python scripts/02_train_cv.py --negatives data/interim/negatives.csv \\")
    print("              --lm-embeddings " + a.out)


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()
