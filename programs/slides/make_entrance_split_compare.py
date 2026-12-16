"""Kodak24 の復元画像を，PICO 論文（arXiv:2605.05148）の Figure 2 と同じ配置で並べた図を作る．

配置:
    中央: 画像全体を縦の線で左右に分け，左半分に原画像，右半分に BFR-CAE（--right で変更可）の復元画像を表示する．
    左右の列: 拡大した切り出し画像を上から Original，BFR-CAE，VP-CAE，CAE，JPEG の順に縦に並べる．
              切り出し位置は，原画像の勾配の大きさの和が最大になる場所を，左半分と右半分から 1 か所ずつ自動で選ぶ．
              似た場所が選ばれた画像は MANUAL_CROPS で手で指定する．
    各画像の左下に「手法名, bpp, PSNR」のラベルを英語で付ける．

各手法の条件（いずれも 2 bpp 以下）:
    BFR-CAE: ex0011（BER 0.1 で学習，50 エポック），ビット反転なしで画像全体を一度に処理，2.00 bpp．
    VP-CAE : ex003 の D̃=128（seed 0），2.00 bpp．保存済みの復元画像を読む．
    CAE    : Theis の CAE の再現実装（/home/user/workspace/theis-cae，読み取りのみ）の全設定のうち，
             その画像で bpp が 2 以下かつ PSNR が最大のもの．保存済みの復元画像を読む．
    JPEG   : 4:2:0，ハフマン表の最適化あり，bpp が 2 以下で品質が最大のもの．

出力:
    slides/entrance/figures/split_compare/fig_split_compare_{画像名}[_{手法}].png / .pdf（右半分が BFR-CAE 以外のときは末尾に手法名）
    slides/entrance/figures/split_compare/split_compare_{画像名}[_{手法}].json（各手法の bpp，PSNR，切り出し位置）

使い方:
    python programs/slides/make_entrance_split_compare.py kodim04 kodim07 kodim15 kodim19 kodim23
    python programs/slides/make_entrance_split_compare.py kodim04 kodim23 --right vpcae
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_entrance_recon as base  # noqa: E402

ROOT = base.ROOT
OUT = ROOT / "slides" / "entrance" / "figures" / "split_compare"
FONT = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
VPCAE_DIR = ROOT / "outputs" / "ex003_kodak_vpcae_theis" / "vpcae_theis" / "Dt128" / "0" / "kodak"
CAE_DIR = Path("/home/user/workspace/theis-cae/outputs/ex001_kodak_cae/CAE")  # 読み取りのみ
CAE_MODELS = ["0.01_96", "0.05_96", "0.2_64"]

ORDER = ["orig", "bfr", "vpcae", "cae", "jpeg"]  # 切り出しの列で上から並べる順
NAMES = {"orig": "Original", "bfr": "BFR-CAE", "vpcae": "VP-CAE", "cae": "CAE", "jpeg": "JPEG"}
SCALE = 2  # 中央の画像の拡大率（出力画素 / 元画像の画素）
CROP_ASPECT = 1.4  # 切り出しの 幅 / 高さ
GAP = 12  # 列の間の余白（出力画素）
BG = (40, 44, 52)
# 自動選択では似た場所が選ばれた画像だけ，切り出しの左上 (x, y) を手で指定する
MANUAL_CROPS = {"kodim04": [(178, 290), (236, 590)]}


def psnr(a, b):
    """uint8 画像どうしの PSNR [dB]．

    Args:
        a, b (np.ndarray): (H, W, 3) uint8．
    Returns:
        float: PSNR．
    """
    return base.psnr(a, b)


def best_cae(image):
    """その画像で bpp が 2 以下かつ PSNR が最大の CAE の設定を選び，復元画像を読む．

    Args:
        image (str): 画像名（例 "kodim04"）．
    Returns:
        tuple[np.ndarray, dict]: 復元画像 (H, W, 3) uint8，設定と数値（model，setting，bpp，psnr）．
    """
    df = pd.concat([pd.read_csv(CAE_DIR / m / "0" / "kodak" / "per_image.csv") for m in CAE_MODELS], ignore_index=True)
    df = df[(df.image == image) & (df.bpp <= base.TARGET_BPP)]
    row = df.loc[df.psnr.idxmax()]
    path = CAE_DIR / row.model / "0" / "kodak" / "reconstructions" / row.setting / f"{image}.png"
    rec = np.asarray(Image.open(path).convert("RGB"))
    return rec, {"model": row.model, "setting": row.setting, "bpp": float(row.bpp), "psnr_csv": float(row.psnr)}


def load_methods(image):
    """原画像と 4 手法の復元画像，ラベル用の数値を用意する．

    Args:
        image (str): 画像名．
    Returns:
        tuple[dict[str, np.ndarray], dict]: 画像（キーは ORDER，各 (H, W, 3) uint8），各手法の数値．
    """
    names = sorted(p.stem for p in Path(base.KODAK_DIR).glob("*.png"))
    orig = np.asarray(Image.open(Path(base.KODAK_DIR) / f"{image}.png").convert("RGB"))
    bfr, _ = base.bfr_cae(names.index(image))
    vpcae = np.asarray(Image.open(VPCAE_DIR / "recon" / f"{image}.png").convert("RGB"))
    vp_row = pd.read_csv(VPCAE_DIR / "per_image.csv").set_index("image").loc[image]
    cae, cae_info = best_cae(image)
    jpg, jpg_bpp, q = base.jpeg_at_bpp(orig, base.TARGET_BPP)
    imgs = {"orig": orig, "bfr": bfr, "vpcae": vpcae, "cae": cae, "jpeg": jpg}
    for k, v in imgs.items():
        assert v.shape == orig.shape, (k, v.shape, orig.shape)
    info = {
        "bfr": {"bpp": base.TARGET_BPP},
        "vpcae": {"bpp": float(vp_row.bpp), "D_tilde": 128, "psnr_csv": float(vp_row.psnr)},
        "cae": cae_info,
        "jpeg": {"bpp": jpg_bpp, "quality": q, "subsampling": "4:2:0", "optimize": True},
    }
    for k in info:
        info[k]["psnr"] = psnr(orig, imgs[k])
    return imgs, info


def crop_positions(orig, crop_w, crop_h):
    """原画像の勾配の大きさの和が最大になる切り出し位置を，左半分と右半分から 1 か所ずつ選ぶ．

    Args:
        orig (np.ndarray): (H, W, 3) uint8．
        crop_w, crop_h (int): 切り出しの幅と高さ（元画像の画素）．
    Returns:
        list[tuple[int, int]]: [(x, y) 左, (x, y) 右]，各切り出しの左上．
    """
    g = orig.astype(np.float64).mean(axis=2)
    energy = np.zeros_like(g)
    energy[:, 1:] += np.abs(np.diff(g, axis=1))
    energy[1:, :] += np.abs(np.diff(g, axis=0))
    energy[:2, :] = energy[-2:, :] = energy[:, :2] = energy[:, -2:] = 0  # 画像の枠の黒線を除く
    ii = np.pad(energy.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    h, w = g.shape
    out = []
    for x_lo, x_hi in ((0, w // 2 - crop_w), (w // 2, w - crop_w)):
        best, pos = -1.0, (0, 0)
        for y in range(0, h - crop_h + 1, 4):
            for x in range(x_lo, x_hi + 1, 4):
                s = ii[y + crop_h, x + crop_w] - ii[y, x + crop_w] - ii[y + crop_h, x] + ii[y, x]
                if s > best:
                    best, pos = s, (x, y)
        out.append(pos)
    return out


def label_text(key, info):
    """ラベル文字列を作る．

    Args:
        key (str): 手法のキー．
        info (dict): load_methods の数値．
    Returns:
        str: 例 "BFR-CAE, 2.00 bpp, 26.05 dB"．原画像は "Original"．
    """
    if key == "orig":
        return NAMES[key]
    return f"{NAMES[key]}, {info[key]['bpp']:.2f} bpp, {info[key]['psnr']:.2f} dB"


def draw_label(draw, x, y_bottom, text, font):
    """明るい角丸の背景付きでラベルを描く．

    Args:
        draw (PIL.ImageDraw.ImageDraw): 描画先．
        x, y_bottom (int): ラベルの左下の座標（出力画素）．
        text (str): ラベル文字列．
        font (PIL.ImageFont.FreeTypeFont): フォント．
    """
    l, t, r, b = draw.textbbox((0, 0), text, font=font)
    pad = 5
    draw.rounded_rectangle((x, y_bottom - (b - t) - 2 * pad, x + (r - l) + 2 * pad, y_bottom), radius=6, fill=(235, 235, 235))
    draw.text((x + pad - l, y_bottom - (b - t) - pad - t), text, font=font, fill=(0, 0, 0))


def crop_column(imgs, info, pos, crop_w, crop_h, zoom, font):
    """1 列分の切り出し画像（ORDER の順に縦に並べる）を作る．

    Args:
        imgs (dict[str, np.ndarray]): 画像．
        info (dict): 数値．
        pos (tuple[int, int]): 切り出しの左上 (x, y)．
        crop_w, crop_h (int): 切り出しの大きさ（元画像の画素）．
        zoom (int): 拡大率（出力画素 / 元画像の画素）．
        font (PIL.ImageFont.FreeTypeFont): フォント．
    Returns:
        PIL.Image: (crop_w*zoom, crop_h*zoom*len(ORDER)) の RGB 画像．
    """
    x, y = pos
    tw, th = crop_w * zoom, crop_h * zoom
    col = Image.new("RGB", (tw, th * len(ORDER)), BG)
    draw = ImageDraw.Draw(col)
    for i, key in enumerate(ORDER):
        tile = Image.fromarray(imgs[key][y:y + crop_h, x:x + crop_w]).resize((tw, th), Image.NEAREST)
        col.paste(tile, (0, i * th))
        if i:
            draw.line([(0, i * th), (tw, i * th)], fill=BG, width=4)
        draw_label(draw, 6, (i + 1) * th - 6, label_text(key, info), font)
    return col


def split_center(imgs, info, positions, crop_w, crop_h, font, right="bfr"):
    """中央の画像（左半分が原画像，右半分が right の手法）を作り，切り出し位置の枠と下部のラベルを描く．

    Args:
        imgs (dict[str, np.ndarray]): 画像．
        info (dict): 数値．
        positions (list[tuple[int, int]]): 切り出しの左上．
        crop_w, crop_h (int): 切り出しの大きさ．
        font (PIL.ImageFont.FreeTypeFont): フォント．
        right (str): 右半分に表示する手法のキー（ORDER の "orig" 以外）．
    Returns:
        PIL.Image: (W*SCALE, H*SCALE) の RGB 画像．
    """
    h, w, _ = imgs["orig"].shape
    arr = imgs[right].copy()
    arr[:, : w // 2] = imgs["orig"][:, : w // 2]
    center = Image.fromarray(arr).resize((w * SCALE, h * SCALE), Image.NEAREST)
    draw = ImageDraw.Draw(center)
    mid = w // 2 * SCALE
    draw.line([(mid, 0), (mid, h * SCALE)], fill=(0, 0, 0), width=4)
    for x, y in positions:
        draw.rectangle((x * SCALE, y * SCALE, (x + crop_w) * SCALE, (y + crop_h) * SCALE), outline=(255, 255, 255), width=3)
    for text, ax, anchor in ((label_text("orig", info), mid - 16, "rs"), (label_text(right, info), mid + 16, "ls")):
        draw.text((ax, h * SCALE - 20), text, font=font, fill=(255, 255, 255), anchor=anchor, stroke_width=3, stroke_fill=(0, 0, 0))
    return center


def make_figure(image, right="bfr"):
    """1 枚の画像について図を作り，PNG，PDF，JSON を保存する．

    Args:
        image (str): 画像名．
        right (str): 中央の右半分に表示する手法のキー．"bfr" 以外ではファイル名の末尾に "_{right}" を付ける．
    Returns:
        dict: 保存した数値．
    """
    imgs, info = load_methods(image)
    h, w, _ = imgs["orig"].shape
    # 切り出しを len(ORDER) 枚縦に並べた高さが中央の画像の高さ（h*SCALE）以下になる最大の整数倍率にする
    zoom = 4 if h > w else 3
    crop_h = h * SCALE // (len(ORDER) * zoom)
    crop_w = int(round(crop_h * CROP_ASPECT))
    positions = MANUAL_CROPS.get(image) or crop_positions(imgs["orig"], crop_w, crop_h)

    small = ImageFont.truetype(str(FONT), 18)
    large = ImageFont.truetype(str(FONT), 30)
    col_l = crop_column(imgs, info, positions[0], crop_w, crop_h, zoom, small)
    col_r = crop_column(imgs, info, positions[1], crop_w, crop_h, zoom, small)
    center = split_center(imgs, info, positions, crop_w, crop_h, large, right)

    canvas = Image.new("RGB", (col_l.width + center.width + col_r.width + 4 * GAP, center.height + 2 * GAP), BG)
    top_side = GAP + (center.height - col_l.height) // 2
    canvas.paste(col_l, (GAP, top_side))
    canvas.paste(center, (2 * GAP + col_l.width, GAP))
    canvas.paste(col_r, (3 * GAP + col_l.width + center.width, top_side))
    OUT.mkdir(parents=True, exist_ok=True)
    stem = f"fig_split_compare_{image}" + ("" if right == "bfr" else f"_{right}")
    canvas.save(OUT / f"{stem}.png")
    canvas.save(OUT / f"{stem}.pdf", resolution=144)

    result = {"image": image, "center_right": right, "crop_size_wh": [crop_w, crop_h], "crop_zoom": zoom,
              "crop_top_left_xy": [list(p) for p in positions], "methods": info}
    json.dump(result, open(OUT / f"{stem.removeprefix('fig_')}.json", "w"), indent=2)
    return result


def main():
    """コマンドライン引数の画像（省略時は kodim04）について図を作る．--right で中央の右半分の手法を選ぶ．"""
    parser = argparse.ArgumentParser()
    parser.add_argument("images", nargs="*", default=["kodim04"])
    parser.add_argument("--right", default="bfr", choices=ORDER[1:], help="中央の右半分に表示する手法")
    args = parser.parse_args()
    for image in args.images:
        r = make_figure(image, args.right)
        m = r["methods"]
        print(image, " | ".join(f"{NAMES[k]} {m[k]['bpp']:.2f} bpp {m[k]['psnr']:.2f} dB" for k in ORDER[1:]))


if __name__ == "__main__":
    main()
