"""大学院入試の発表スライド（11 枚目「BFR-CAE の問題点」）用の復元画像の比較図を作る．

原画像，JPEG（2 bpp 以下で最大の品質），BFR-CAE（2 bpp，ビット反転なし）を kodim04 で並べる．
BFR-CAE は 10 枚目の図と同じ ex0011 の bfr_cae_fixed（学習時 BER 0.1，seed 0，50 エポック目）を用いる．
50 エポック目の重みは checkpoint_epoch050.pth である（last_checkpoint.pth は 100 エポックへの延長で上書き済み）．
復元画像の PSNR が評価 JSON（eval_kodak_last.json，BER = 0）の値と一致することを確認する．

保存先: slides/entrance/figures/
    recon_kodim04_{orig,jpeg,bfr}.png       : 画像全体
    recon_kodim04_crop_{orig,jpeg,bfr}.png  : 128×128 の切り出し（3 倍に拡大，最近傍）
    fig_recon_kodim04.png / .pdf            : 3 枚を並べた図（画像全体と切り出し）
    recon_kodim04.json                      : bpp，PSNR，JPEG の品質，切り出し位置，評価 JSON との一致

実行例:
    .venv_pytorch/bin/python programs/slides/make_entrance_recon.py
"""

import io
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "programs" / "ex001_div2k_bfr_cae"))
from data import KODAK_DIR, kodak_dataset  # noqa: E402
from model import CAE, load_model  # noqa: E402

RUN = ROOT / "outputs" / "ex0011_div2k_bfr_cae_div2kval" / "bfr_cae_fixed" / "lc128_lr0.0001_ber0.1_bs32" / "0"
CKPT = RUN / "checkpoint_epoch050.pth"
OUT = ROOT / "slides" / "entrance" / "figures"
FONT = ROOT / ".ai" / "pptx-render" / "programs" / "pptx_renderer" / "fonts" / "vendor" / "BIZUDGothic-Regular.ttf"
IMAGE = "kodim04"
TARGET_BPP = 2.0
CROP, SCALE = 128, 3


def psnr(a, b):
    """uint8 画像どうしの PSNR [dB]．

    Args:
        a, b (np.ndarray): (H,W,3) uint8．
    Returns:
        float: PSNR．
    """
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float(10 * np.log10(255.0 ** 2 / mse))


def jpeg_at_bpp(img, target):
    """4:2:0，ハフマン表の最適化ありの JPEG で，bpp が target 以下になる最大の品質を探す．

    Args:
        img (np.ndarray): (H,W,3) uint8．
        target (float): 目標の bpp（ファイル全体のバイト数から計算する）．
    Returns:
        tuple[np.ndarray, float, int]: 復元画像，bpp，品質．
    """
    h, w, _ = img.shape
    best = None
    for q in range(1, 101):
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="JPEG", quality=q, subsampling=2, optimize=True)
        bpp = buf.tell() * 8 / (h * w)
        if bpp > target:
            break
        buf.seek(0)
        best = (np.asarray(Image.open(buf).convert("RGB")), bpp, q)
    return best


@torch.no_grad()
def bfr_cae(img_index):
    """BFR-CAE（ビット反転なし）で復元し，評価 JSON の PSNR と比べる．

    Args:
        img_index (int): Kodak データセットでの画像の番号．
    Returns:
        tuple[np.ndarray, float]: 復元画像 (H,W,3) uint8，評価 JSON の PSNR．
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ev = json.load(open(RUN / "eval_kodak_last.json"))
    assert ev["checkpoint"]["epoch"] == 50
    ref = ev["results"][0]
    assert ref["ber"] == 0.0
    model = load_model(CAE, CKPT, latent_channels=128).to(device).eval()
    x = kodak_dataset()[img_index].unsqueeze(0).to(device)
    x_hat, _, _ = model(x)
    mse = torch.mean((x_hat - x) ** 2).item()
    psnr_float = 10 * np.log10(1.0 / mse)
    eval_psnr = ref["per_image"][img_index]["psnr"]
    assert abs(psnr_float - eval_psnr) < 1e-3, (psnr_float, eval_psnr)
    rec = (x_hat[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255 + 0.5).astype(np.uint8)
    return rec, eval_psnr


def crop_position(orig, rec):
    """BFR-CAE の二乗誤差が最大になる CROP×CROP の位置を 8 画素刻みで探す．

    Args:
        orig, rec (np.ndarray): (H,W,3) uint8．
    Returns:
        tuple[int, int]: (top, left)．
    """
    err = ((orig.astype(np.float64) - rec.astype(np.float64)) ** 2).sum(axis=2)
    ii = np.pad(err.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    best, pos = -1.0, (0, 0)
    for top in range(0, err.shape[0] - CROP + 1, 8):
        for left in range(0, err.shape[1] - CROP + 1, 8):
            s = ii[top + CROP, left + CROP] - ii[top, left + CROP] - ii[top + CROP, left] + ii[top, left]
            if s > best:
                best, pos = s, (top, left)
    return pos


def figure(images, labels, pos):
    """画像全体（上段）と切り出し（下段）を並べた図を保存する．"""
    font_manager.fontManager.addfont(str(FONT))
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(FONT)).get_name()
    top, left = pos
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 10.2), gridspec_kw={"height_ratios": [1.5, 1.0]})
    for j, (img, label) in enumerate(zip(images, labels)):
        axes[0, j].imshow(img)
        axes[0, j].add_patch(Rectangle((left, top), CROP, CROP, fill=False, ec="yellow", lw=2))
        axes[0, j].set_title(label, fontsize=17)
        axes[1, j].imshow(img[top:top + CROP, left:left + CROP], interpolation="nearest")
        for ax in axes[:, j]:
            ax.set_xticks([]), ax.set_yticks([])
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_recon_{IMAGE}.{ext}", dpi=200)
    plt.close(fig)


def main():
    """図と数値を作る．"""
    OUT.mkdir(parents=True, exist_ok=True)
    names = sorted(p.stem for p in Path(KODAK_DIR).glob("*.png"))
    idx = names.index(IMAGE)
    orig = np.asarray(Image.open(Path(KODAK_DIR) / f"{IMAGE}.png").convert("RGB"))
    bfr, bfr_eval_psnr = bfr_cae(idx)
    assert bfr.shape == orig.shape
    jpg, jpg_bpp, q = jpeg_at_bpp(orig, TARGET_BPP)
    pos = crop_position(orig, bfr)
    rows = {"orig": orig, "jpeg": jpg, "bfr": bfr}
    for key, img in rows.items():
        Image.fromarray(img).save(OUT / f"recon_{IMAGE}_{key}.png")
        c = Image.fromarray(img[pos[0]:pos[0] + CROP, pos[1]:pos[1] + CROP])
        c.resize((CROP * SCALE, CROP * SCALE), Image.NEAREST).save(OUT / f"recon_{IMAGE}_crop_{key}.png")
    info = {"image": IMAGE, "crop_top_left": list(pos), "crop_size": CROP,
            "jpeg": {"bpp": jpg_bpp, "quality": q, "subsampling": "4:2:0", "optimize": True, "psnr": psnr(orig, jpg)},
            "bfr_cae": {"bpp": TARGET_BPP, "psnr_uint8": psnr(orig, bfr), "psnr_eval_json": bfr_eval_psnr,
                        "checkpoint": str(CKPT.relative_to(ROOT)), "epoch": 50, "ber": 0.0}}
    labels = ["原画像", f"JPEG\n{jpg_bpp:.2f} bpp, {info['jpeg']['psnr']:.2f} dB",
              f"BFR-CAE\n{TARGET_BPP:.2f} bpp, {info['bfr_cae']['psnr_uint8']:.2f} dB"]
    figure(list(rows.values()), labels, pos)
    json.dump(info, open(OUT / f"recon_{IMAGE}.json", "w"), indent=2, ensure_ascii=False)
    print(json.dumps(info, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
