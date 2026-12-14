"""BFR-CAE の復元を，画像全体での処理と 128×128 のパッチごとの処理で比べる（kodim04，ビット反転なし）．

学会（2026 年 9 月）のスライドの BFR-CAE の復元画像に見られた格子状のノイズが，パッチごとの処理によるものかを確かめる．
パッチごとの処理は，研究室の参照実装（../autoencoder/src/visualize.py の reconstruct_with_patches）と同じく，
画像を 128×128 に分け，各パッチを独立に Encoder → 二値化 → Decoder → クリップして並べる．
モデルは make_entrance_recon.py と同じ ex0011 の bfr_cae_fixed（学習時 BER 0.1，seed 0，50 エポック目）である．

保存先: slides/entrance/figures/
    recon_kodim04_bfr_patch.png              : パッチごとに処理した復元画像
    fig_recon_kodim04_patch.png / .pdf       : 原画像，画像全体での処理，パッチごとの処理（上段: 全体，下段: 学会のスライドと同じ範囲の拡大）
    fig_recon_kodim04_jpeg_patch.png / .pdf  : 原画像，JPEG（2 bpp 以下で最大の品質），パッチごとの処理（同じ配置）
    fig_recon_kodim04_jpeg_whole.png / .pdf  : 原画像，JPEG，画像全体での処理（同じ配置）
    recon_kodim04_patch.json                 : PSNR と，128 画素ごとの境目の段差
    recon_kodim04_box_{orig,jpeg,patch,whole}.png      : 黄色の枠を描いた画像全体（スライドに個別に置く用）
    recon_kodim04_confcrop_{orig,jpeg,patch,whole}.png : 枠内の拡大（2 倍，最近傍）

実行例:
    .venv_pytorch/bin/python programs/slides/make_entrance_recon_patch.py
"""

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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_entrance_recon as base  # noqa: E402  （ex001 のモジュールへのパスも設定される）
from data import KODAK_DIR, kodak_dataset  # noqa: E402
from model import CAE, load_model  # noqa: E402

PATCH = 128
# 学会のスライド 16 ページの切り抜き（srcRect: 左 48.624%，下 63.805% を除く）を画素に直した範囲
CONF_LEFT, CONF_BOTTOM = 0.48624, 0.63805


@torch.no_grad()
def reconstruct_patches(model, x):
    """画像を PATCH×PATCH に分け，各パッチを独立に符号化・復号して並べる．

    Args:
        model (CAE): モデル．
        x (torch.Tensor): (1,3,H,W)，[0,1]．H，W は PATCH の倍数．
    Returns:
        torch.Tensor: (1,3,H,W)．
    """
    _, _, h, w = x.shape
    assert h % PATCH == 0 and w % PATCH == 0
    out = torch.zeros_like(x)
    for i in range(0, h, PATCH):
        for j in range(0, w, PATCH):
            x_hat, _, _ = model(x[:, :, i:i + PATCH, j:j + PATCH])
            out[:, :, i:i + PATCH, j:j + PATCH] = x_hat
    return out


def seam_ratio(img):
    """128 画素ごとの境目の段差と，それ以外（8 画素ごとの位置を除く）の段差の比を返す．

    Args:
        img (np.ndarray): (H,W,3) uint8．
    Returns:
        dict[str, float]: 横方向と縦方向の比．
    """
    a = img.astype(np.float64)
    res = {}
    for axis, name, red in ((1, "horizontal", (0, 2)), (0, "vertical", (1, 2))):
        d = np.abs(np.diff(a, axis=axis)).mean(axis=red)
        idx = np.arange(len(d))
        res[name] = float(d[idx % PATCH == PATCH - 1].mean() / d[idx % 8 != 7].mean())
    return res


def save_parts(images, region):
    """スライドに個別に置くための画像を保存する（黄色の枠を描いた画像全体と，枠内の拡大）．

    Args:
        images (dict[str, np.ndarray]): 名前 → (H,W,3) uint8．
        region (tuple[int, int, int, int]): 拡大する範囲 (top, left, height, width)．
    """
    from PIL import ImageDraw
    top, left, h, w = region
    for key, img in images.items():
        im = Image.fromarray(img)
        boxed = im.copy()
        ImageDraw.Draw(boxed).rectangle([left, top, left + w - 1, top + h - 1], outline=(255, 255, 0), width=4)
        boxed.save(base.OUT / f"recon_{base.IMAGE}_box_{key}.png")
        crop = im.crop((left, top, left + w, top + h))
        crop.resize((w * 2, h * 2), Image.NEAREST).save(base.OUT / f"recon_{base.IMAGE}_confcrop_{key}.png")


def to_uint8(x):
    """(1,3,H,W) の [0,1] を (H,W,3) uint8 にする．"""
    return (x[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255 + 0.5).astype(np.uint8)


def figure(images, labels, region, stem):
    """上段に画像全体，下段に学会のスライドと同じ範囲の拡大を並べる．

    Args:
        images (list[np.ndarray]): (H,W,3) uint8 の画像．
        labels (list[str]): 各列の見出し．
        region (tuple[int, int, int, int]): 拡大する範囲 (top, left, height, width)．
        stem (str): 保存するファイル名（拡張子なし）．
    """
    font_manager.fontManager.addfont(str(base.FONT))
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(base.FONT)).get_name()
    top, left, h, w = region
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 10.4), gridspec_kw={"height_ratios": [1.5, 1.05]})
    for j, (img, label) in enumerate(zip(images, labels)):
        axes[0, j].imshow(img)
        axes[0, j].add_patch(Rectangle((left, top), w, h, fill=False, ec="yellow", lw=2))
        axes[0, j].set_title(label, fontsize=16)
        axes[1, j].imshow(img[top:top + h, left:left + w], interpolation="nearest")
        for ax in axes[:, j]:
            ax.set_xticks([]), ax.set_yticks([])
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(base.OUT / f"{stem}.{ext}", dpi=200)
    plt.close(fig)


def main():
    """画像全体とパッチごとの復元を比べる．"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    names = sorted(p.stem for p in Path(KODAK_DIR).glob("*.png"))
    idx = names.index(base.IMAGE)
    orig = np.asarray(Image.open(Path(KODAK_DIR) / f"{base.IMAGE}.png").convert("RGB"))
    whole, eval_psnr = base.bfr_cae(idx)  # 画像全体（評価 JSON との一致を確認済み）
    model = load_model(CAE, base.CKPT, latent_channels=128).to(device).eval()
    x = kodak_dataset()[idx].unsqueeze(0).to(device)
    patch = to_uint8(reconstruct_patches(model, x))
    Image.fromarray(patch).save(base.OUT / f"recon_{base.IMAGE}_bfr_patch.png")
    hh, ww, _ = orig.shape
    left = int(round(CONF_LEFT * ww))
    height = int(round((1 - CONF_BOTTOM) * hh))
    region = (0, left, height, ww - left)
    info = {"image": base.IMAGE, "patch_size": PATCH, "conference_region_top_left_h_w": list(region),
            "whole": {"psnr": base.psnr(orig, whole), "psnr_eval_json": eval_psnr, "seam_ratio": seam_ratio(whole)},
            "patch": {"psnr": base.psnr(orig, patch), "seam_ratio": seam_ratio(patch)},
            "original_seam_ratio": seam_ratio(orig)}
    labels = ["原画像", f"BFR-CAE (画像全体)\n{info['whole']['psnr']:.2f} dB",
              f"BFR-CAE (128×128パッチ)\n{info['patch']['psnr']:.2f} dB"]
    figure([orig, whole, patch], labels, region, f"fig_recon_{base.IMAGE}_patch")
    jpg, jpg_bpp, q = base.jpeg_at_bpp(orig, base.TARGET_BPP)
    info["jpeg"] = {"bpp": jpg_bpp, "quality": q, "subsampling": "4:2:0", "optimize": True, "psnr": base.psnr(orig, jpg)}
    labels = ["原画像", f"JPEG\n{jpg_bpp:.2f} bpp, {info['jpeg']['psnr']:.2f} dB",
              f"BFR-CAE (128×128パッチ)\n{base.TARGET_BPP:.2f} bpp, {info['patch']['psnr']:.2f} dB"]
    figure([orig, jpg, patch], labels, region, f"fig_recon_{base.IMAGE}_jpeg_patch")
    labels[2] = f"BFR-CAE (画像全体)\n{base.TARGET_BPP:.2f} bpp, {info['whole']['psnr']:.2f} dB"
    figure([orig, jpg, whole], labels, region, f"fig_recon_{base.IMAGE}_jpeg_whole")
    save_parts({"orig": orig, "jpeg": jpg, "patch": patch, "whole": whole}, region)
    json.dump(info, open(base.OUT / f"recon_{base.IMAGE}_patch.json", "w"), indent=2, ensure_ascii=False)
    print(json.dumps(info, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
