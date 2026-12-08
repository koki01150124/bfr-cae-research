"""order_017：学習していない種類の画像で，AE 単体と VP-CAE を評価する．

評価するもの（追加の学習はしない）:
    AE 単体 : order_016 で学習した AE（3 層構造，Theis 構造，各 seed 0〜2，1,000,000 更新）で，z をそのまま復元する．
    VP-CAE  : 同じ AE と，order_016 で学習した V（patterns.pt の V，μ，tol）で，D̃ = 32，64，128（0.5，1.0，2.0 bpp）．
              符号化は vpcae.py と同じ BCD（推論の初期値は Bernoulli(0.5)，seed 固定）．
評価セット: kodak（基準），shapes，synla，noise，scid（datasets/ex003_kodak_vpcae_theis/ood/ にあるもの）．
指標: PSNR，SSIM，MS-SSIM（再現実装の metrics.py．0〜255 にクリップして整数に丸めた画像），
      特徴量の近似の相対誤差 ‖z − μ − Va‖² / ‖z − μ‖²（画像内の全位置の和の比．V の学習時と同じ定義）．
画像の大きさが 8 の倍数でない場合は，右端と下端を反射パディングして符号化し，元の大きさに切り戻して評価する．
保存先: outputs/ex003_kodak_vpcae_theis/ood/
    {セット}/{arch}/{seed}/per_image.csv（条件ごとの画像別の値），recon/{条件}/{画像}.png（seed 0 のみ）
    summary.csv（セット，構造，条件ごとに，seed ごとの画像平均の 3 seed の平均と標準偏差）

実行例:
    .venv_pytorch/bin/python programs/ex003_kodak_vpcae_theis/ood_eval.py
"""

import argparse
import itertools
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUTPUT_ROOT, PROJECT_ROOT, set_precision  # noqa: E402
from data import latent_to_rows, load_kodak, rows_to_latent, to_tensor  # noqa: E402
from model import round_image  # noqa: E402
from vpcae import _metrics_job, bcd_encode, load_trained_ae, reconstruct_rows  # noqa: E402

OOD_DIR = PROJECT_ROOT / "datasets" / "ex003_kodak_vpcae_theis" / "ood"
OUT = OUTPUT_ROOT / "ood"
SETS = ["kodak", "shapes", "synla", "noise", "scid"]
ARCHS = ["3layer", "theis"]
SEEDS = [0, 1, 2]
DTS = [32, 64, 128]


def load_set(name):
    """評価セットを読み込む．

    Args:
        name (str): セット名．
    Returns:
        list[tuple[str, np.ndarray]] | None: (画像名, (H,W,3) uint8)．セットがなければ None．
    """
    if name == "kodak":
        return load_kodak()
    d = OOD_DIR / name
    if not d.exists():
        return None
    return [(p.stem, np.asarray(Image.open(p).convert("RGB"))) for p in sorted(d.glob("*.png"))]


def load_patterns(arch, seed, dt, device):
    """order_016 で学習した V を読み込む．

    Args:
        arch (str): 構造．
        seed (int): seed．
        dt (int): D̃．
        device (str): 計算デバイス．
    Returns:
        dict: V (D, D̃)，mu (D,)，tol．
    """
    p = torch.load(OUTPUT_ROOT / f"vpcae_{arch}" / f"Dt{dt}" / str(seed) / "patterns.pt")
    return {"V": p["V"].to(device), "mu": p["mu"].to(device), "tol": p["tol"]}


@torch.no_grad()
def code(ae, P, img):
    """1 枚の画像を復元する（P が None なら AE 単体）．

    Args:
        ae (torch.nn.Module): AE．
        P (dict | None): load_patterns の戻り値．
        img (np.ndarray): (H,W,3) uint8．
    Returns:
        tuple[np.ndarray, float]: 復元画像 (H,W,3) uint8，特徴量の相対誤差（AE 単体は nan）．
    """
    dev = next(ae.parameters()).device
    x, (h, w) = to_tensor(img)
    z = ae.encode(x.to(dev))
    rel = float("nan")
    if P is not None:
        rows = latent_to_rows(z)
        A, _ = bcd_encode(rows, P)
        approx = reconstruct_rows(A, P)
        rel = float(((rows - approx).double() ** 2).sum() / ((rows - P["mu"]).double() ** 2).sum())
        z = rows_to_latent(approx, z.shape)
    return round_image(ae.decode(z)[..., :h, :w]), rel


def evaluate(set_name, images, arch, seed, pool, device):
    """1 つのセット，構造，seed について，AE 単体と VP-CAE（3 つの D̃）を評価する．

    Args:
        set_name (str): セット名．
        images (list): load_set の戻り値．
        arch (str): 構造．
        seed (int): seed．
        pool (multiprocessing.Pool): 指標計算用．
        device (str): 計算デバイス．
    Returns:
        pd.DataFrame: 画像別の値（列 condition，bpp，image，psnr，ssim，msssim，rel_err）．
    """
    out = OUT / set_name / arch / str(seed)
    if (out / "per_image.csv").exists():
        return pd.read_csv(out / "per_image.csv")
    ae = load_trained_ae(arch, seed, device)
    conds = [("ae_only", None, np.nan)] + [(f"Dt{dt}", load_patterns(arch, seed, dt, device), dt / 64) for dt in DTS]
    rows, jobs = [], []
    for cond, P, bpp in conds:
        for name, img in images:
            rec, rel = code(ae, P, img)
            if seed == 0:
                (out / "recon" / cond).mkdir(parents=True, exist_ok=True)
                Image.fromarray(rec).save(out / "recon" / cond / f"{name}.png")
            rows.append({"condition": cond, "bpp": bpp, "image": name, "rel_err": rel})
            jobs.append((img, rec))
    for r, m in zip(rows, pool.map(_metrics_job, jobs)):
        r.update(m)
    df = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "per_image.csv", index=False)
    return df


def summarize(frames):
    """seed ごとの画像平均を求め，3 seed の平均と標準偏差をまとめる．

    Args:
        frames (list[pd.DataFrame]): 列 set，arch，seed を加えた画像別の値．
    Returns:
        pd.DataFrame: セット，構造，条件ごとの平均と標準偏差．
    """
    df = pd.concat(frames, ignore_index=True)
    per_seed = df.groupby(["set", "arch", "condition", "seed"])[["psnr", "ssim", "msssim", "rel_err"]].mean()
    g = per_seed.groupby(["set", "arch", "condition"])
    out = g.mean().add_suffix("_mean").join(g.std(ddof=1).add_suffix("_std")).join(g.size().rename("n_seeds"))
    n_img = df.groupby(["set", "arch", "condition", "seed"]).size().groupby(["set", "arch", "condition"]).first()
    return out.join(n_img.rename("n_images")).reset_index()


def main(argv=None):
    """全てのセットを評価し，要約を保存する．"""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sets", nargs="+", default=SETS)
    args = p.parse_args(argv)
    set_precision(False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    frames = []
    with mp.get_context("fork").Pool(12) as pool:
        for set_name in args.sets:
            images = load_set(set_name)
            if images is None:
                print(f"[skip] {set_name}: 評価セットがない")
                continue
            for arch, seed in itertools.product(ARCHS, SEEDS):
                df = evaluate(set_name, images, arch, seed, pool, device)
                frames.append(df.assign(set=set_name, arch=arch, seed=seed))
                m = df[df.condition == "ae_only"].psnr.mean()
                print(f"[{set_name} {arch} s{seed}] AE 単体 {m:.2f} dB | "
                      + " | ".join(f"{c} {df[df.condition == c].psnr.mean():.2f} dB" for c in [f"Dt{d}" for d in DTS]),
                      flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    summ = summarize(frames)
    summ.to_csv(OUT / "summary.csv", index=False)
    print(summ.round(4).to_string())


if __name__ == "__main__":
    main()
