"""order_016 の追加：量子化なしの AE（3 層構造，Theis 構造）の Kodak24 の復元画像と指標．

Encoder の出力 z をそのまま Decoder に入力して復元する（V による近似も丸めも行わない）．
ビットレートは定義されない（z は 32 bit の実数）．
評価（seed 0〜2）: 0〜255 にクリップして整数に丸めた復元画像で PSNR，SSIM，MS-SSIM（再現実装の metrics.py）を計算する．
    保存先: outputs/ex003_kodak_vpcae_theis/ae_{arch}/lr0.0001_bs32/{seed}/kodak_ae_only/（per_image.csv，recon/*.png）
図（seed 0）: Kodak24 の全 24 枚について，原画像，AE（3 層構造），AE（Theis 構造）を並べる．
    拡大位置は復元画像の比較（figures.py）と同じ規則（0.5 bpp で VP-CAE（Theis 構造，seed 0）と CAE の二乗誤差の差が最大の
    128×128 px）で画像ごとに決める．figures.py で選んだ 3 枚は同じ位置になる．
    保存先: outputs/ex003_kodak_vpcae_theis/figures/ae_only_{画像名}.{png,pdf}（拡大），ae_only_{画像名}_full.{png,pdf}（全体），
    tables/ae_only_kodak.csv（構造ごとの 3 seed の平均と標準偏差）

実行例:
    .venv_pytorch/bin/python programs/ex003_kodak_vpcae_theis/ae_only.py
"""

import json
import multiprocessing as mp
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUTPUT_ROOT, set_precision  # noqa: E402
from data import load_kodak, to_tensor  # noqa: E402
from model import round_image  # noqa: E402
from train import run_dir  # noqa: E402
from vpcae import _metrics_job, load_trained_ae  # noqa: E402

ARCHS = [("3layer", "AE (3-layer)"), ("theis", "AE (Theis arch.)")]
SEEDS = [0, 1, 2]
FIG_DIR = OUTPUT_ROOT / "figures"
CROP = 128


@torch.no_grad()
def evaluate(arch, seed, images, pool, device):
    """1 つの AE で Kodak24 を復元し，指標と復元画像を保存する．

    Args:
        arch (str): 構造．
        seed (int): seed．
        images (list[tuple[str, np.ndarray]]): Kodak24．
        pool (multiprocessing.Pool): 指標計算用．
        device (str): 計算デバイス．
    Returns:
        pd.DataFrame: 画像ごとの指標．
    """
    out = run_dir(arch, 1e-4, 32, seed) / "kodak_ae_only"
    if (out / "per_image.csv").exists() and len(list((out / "recon").glob("*.png"))) == len(images):
        return pd.read_csv(out / "per_image.csv")  # 評価済み
    (out / "recon").mkdir(parents=True, exist_ok=True)
    ae = load_trained_ae(arch, seed, device)
    recs = []
    for name, img in images:
        x, (h, w) = to_tensor(img)
        rec = round_image(ae.decode(ae.encode(x.to(device)))[..., :h, :w])
        Image.fromarray(rec).save(out / "recon" / f"{name}.png")
        recs.append((img, rec))
    df = pd.DataFrame([{"image": n, **m} for (n, _), m in zip(images, pool.map(_metrics_job, recs))])
    df.to_csv(out / "per_image.csv", index=False)
    return df


def psnr(a, b):
    """PSNR [dB]．

    Args:
        a (np.ndarray): (H,W,3) uint8．
        b (np.ndarray): (H,W,3) uint8．
    Returns:
        float: PSNR．
    """
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float(10 * np.log10(255.0 ** 2 / max(mse, 1e-10)))


def draw(name, orig, crop, full):
    """原画像と 2 種類の AE（seed 0）の復元画像を横に並べた図を保存する．

    Args:
        name (str): 画像名．
        orig (np.ndarray): 原画像．
        crop (tuple[int, int]): 拡大位置 (top, left)．
        full (bool): True なら画像全体，False なら CROP×CROP の拡大．
    Returns:
        None
    """
    panels = [("Original", orig, None)]
    for arch, label in ARCHS:
        rec = np.asarray(Image.open(run_dir(arch, 1e-4, 32, 0) / "kodak_ae_only" / "recon" / f"{name}.png"))
        panels.append((label, rec, psnr(orig, rec)))
    h, w = orig.shape[:2]
    size = (3 * 4.0 * w / h, 4.4) if full else (3 * 3.2, 3.7)
    fig, axes = plt.subplots(1, 3, figsize=size)
    for ax, (label, img, p) in zip(axes, panels):
        ax.imshow(img if full else img[crop[0]:crop[0] + CROP, crop[1]:crop[1] + CROP], interpolation="nearest")
        ax.set_title(label, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        if p is not None:
            ax.set_xlabel(f"{p:.2f} dB (no quantization)", fontsize=9)
    fig.suptitle(name + ("" if full else f" (crop {CROP}x{CROP} at top={crop[0]}, left={crop[1]})"), fontsize=10)
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(FIG_DIR / f"ae_only_{name}{'_full' if full else ''}.{ext}", dpi=200)
    plt.close(fig)


def main():
    """全ての AE を評価し，表と図を作る．"""
    set_precision(False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    images = load_kodak()
    rows = []
    with mp.get_context("fork").Pool(12) as pool:
        for arch, _ in ARCHS:
            for seed in SEEDS:
                df = evaluate(arch, seed, images, pool, device)
                rows.append({"arch": arch, "seed": seed, **df[["psnr", "ssim", "msssim"]].mean().to_dict()})
    per_seed = pd.DataFrame(rows)
    table = per_seed.groupby("arch")[["psnr", "ssim", "msssim"]].agg(["mean", "std"])
    (FIG_DIR / "tables").mkdir(parents=True, exist_ok=True)
    table.to_csv(FIG_DIR / "tables" / "ae_only_kodak.csv")
    print(table.round(4).to_string())
    crops = {}
    for name, img in images:
        crops[name] = crop_for(name, img)
        for full in (False, True):
            draw(name, img, crops[name], full)
    json.dump(crops, open(FIG_DIR / "ae_only_crops.json", "w"), indent=1)
    for r in json.load(open(FIG_DIR / "figure5_selection.json")):  # 復元画像の比較と同じ位置であることの確認
        assert list(crops[r["image"]]) == r["crop_top_left"], r["image"]


def crop_for(name, orig):
    """拡大位置を，復元画像の比較と同じ規則で決める．

    Args:
        name (str): 画像名．
        orig (np.ndarray): 原画像．
    Returns:
        tuple[int, int]: (top, left)．
    """
    import figures  # 図の規則（cae_at，crop_position，vpcae_rec）をそのまま用いる
    cae = crop_for.cae if hasattr(crop_for, "cae") else figures.cae_candidates()
    crop_for.cae = cae
    vp = figures.vpcae_rec("theis", int(figures.SELECT_BPP * 64), name)
    return tuple(int(v) for v in figures.crop_position(orig, vp, figures.cae_at(cae, name, figures.SELECT_BPP)["rec"]))


if __name__ == "__main__":
    main()
