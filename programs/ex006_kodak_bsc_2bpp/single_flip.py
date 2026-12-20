"""order_021：1 ビットだけを反転したときの影響（Kodak24）．

固定長の手法（vpcae，binary_cae，bfr_cae．学習 seed 0）:
    画像ごとに特徴量の位置 (y, x) を乱数で 16 か所選び，各位置でビット j（0〜127）を 1 つだけ反転する．
    反転の影響は Decoder の受容野の中に留まるため，位置の周り（特徴量で ±WINDOW_R）の窓だけを復号して差を求め，
    全体の画像の指標に換算する．窓の内側の縁（画像の端に接しない辺）から BORDER 画素以内の差の最大値
    border_max を記録し，影響が窓に収まっていることを確かめる．
可変長の手法（cae，jpeg）:
    画像ごとに，データ部のビットを乱数で 100 個選び，1 つずつ反転して全体を復号する．

記録する値（行ごと．画像の画素値は 0〜255）:
    delta_psnr    : クリーンな復元の PSNR − 反転後の PSNR（原画像に対する）
    mse_hat_tilde : クリーンな復元と反転後の復元の MSE（画像全体の画素数で割る）
    changed_px    : 丸めた画素値が 1 つでも変わった画素の数
    max_abs_diff  : 反転前後の復元の画素値の差の最大値
    failed, decoded_frac, bit_frac（可変長のみ．bit_frac はデータ部の中の反転位置の割合）
    vnorm2, znorm2（VP-CAE のみ．‖v_j‖² と，その位置の ‖V a‖²）
保存先: outputs/ex006_kodak_bsc_2bpp/{手法}/{seed}/single_flip.csv，single_examples/

実行例（プロジェクトのルートから）:
    .venv_pytorch/bin/python programs/ex006_kodak_bsc_2bpp/single_flip.py
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bitflip import OUTPUT_ROOT, build_method  # noqa: E402
from ext import d3, set_precision  # noqa: E402

METHODS = ["vpcae", "binary_cae", "bfr_cae", "cae", "jpeg"]
SF_SEED = 2026
N_POSITIONS = 16
N_STREAM_FLIPS = 100
WINDOW_R = 8          # 窓の半径（特徴量の位置の数）．窓は 17×17（画素で 136×136）
BORDER = 16           # 窓の内側の縁から border_max を測る幅（画素）
EXAMPLE_IMAGE = "kodim04"


def psnr_from_se(se, n):
    """二乗誤差の和から PSNR を求める．

    Args:
        se (float): 二乗誤差の和．
        n (int): 要素数（H × W × 3）．
    Returns:
        float: PSNR [dB]．
    """
    return float(10 * np.log10(255 ** 2 / (se / n)))


def window(y, x, h, w):
    """位置 (y, x) の周りの窓（画像の端で切る）．

    Args:
        y, x (int): 特徴量の位置．
        h, w (int): 特徴量の大きさ．
    Returns:
        tuple[int, int, int, int]: y0, y1, x0, x1．
    """
    return max(0, y - WINDOW_R), min(h, y + WINDOW_R + 1), max(0, x - WINDOW_R), min(w, x + WINDOW_R + 1)


def border_mask(y0, y1, x0, x1, h, w):
    """窓の内側の縁（画像の端に接しない辺）から BORDER 画素以内の領域．

    Args:
        y0, y1, x0, x1 (int): 窓（特徴量の位置）．
        h, w (int): 特徴量の大きさ．
    Returns:
        np.ndarray: bool (8(y1-y0), 8(x1-x0))．
    """
    m = np.zeros((8 * (y1 - y0), 8 * (x1 - x0)), dtype=bool)
    if y0 > 0:
        m[:BORDER] = True
    if y1 < h:
        m[-BORDER:] = True
    if x0 > 0:
        m[:, :BORDER] = True
    if x1 < w:
        m[:, -BORDER:] = True
    return m


@torch.no_grad()
def fixed_position(method, bits, img, clean_round, se_clean, y, x):
    """1 つの位置で 128 ビットをそれぞれ反転した影響を求める．

    Args:
        method: 固定長の手法（decode_float を持つ）．
        bits (torch.Tensor): (128, h, w) の符号．
        img (np.ndarray): 原画像 (H,W,3) uint8．
        clean_round (np.ndarray): クリーンな復元 (H,W,3) uint8（全体を復号したもの）．
        se_clean (float): クリーンな復元の二乗誤差の和．
        y, x (int): 位置．
    Returns:
        list[dict]: ビットごとの行．
    """
    k, h, w = bits.shape
    y0, y1, x0, x1 = window(y, x, h, w)
    wb = bits[:, y0:y1, x0:x1]
    batch = wb[None].repeat(k + 1, 1, 1, 1)
    j = torch.arange(k, device=bits.device)
    batch[j + 1, j, y - y0, x - x0] = 1 - batch[j + 1, j, y - y0, x - x0]
    out = method.decode_float(batch)
    diff = (out[1:] - out[0]).permute(0, 2, 3, 1).cpu().numpy()            # (128, 8wh, 8ww, 3)
    sl = (slice(8 * y0, 8 * y1), slice(8 * x0, 8 * x1))
    base = clean_round[sl].astype(np.float64)
    new = np.clip(np.round(base[None] + diff), 0, 255)                     # 窓の中の反転後の復元
    orig = img[sl].astype(np.float64)
    se_old = ((orig - base) ** 2).sum()
    se_new = ((orig[None] - new) ** 2).sum(axis=(1, 2, 3))
    shift = ((new - base[None]) ** 2).sum(axis=(1, 2, 3))
    bm = border_mask(y0, y1, x0, x1, h, w)
    n = img.size
    rows = []
    for b in range(k):
        rows.append({"pos_y": y, "pos_x": x, "bit": b, "bit_value": int(bits[b, y, x].item()),
                     "delta_psnr": psnr_from_se(se_clean, n) - psnr_from_se(se_clean - se_old + se_new[b], n),
                     "mse_hat_tilde": float(shift[b] / n),
                     "changed_px": int((new[b] != base).any(axis=2).sum()),
                     "max_abs_diff": float(np.abs(diff[b]).max()),
                     "border_max": float(np.abs(diff[b][bm]).max()) if bm.any() else 0.0})
    return rows


def vp_extra(method, bits, y, x):
    """VP-CAE の ‖v_j‖² と，位置 (y, x) の ‖V a‖²．

    Args:
        method (VPCAE): VP-CAE．
        bits (torch.Tensor): (128, h, w)．
        y, x (int): 位置．
    Returns:
        tuple[np.ndarray, float]: ‖v_j‖² (128,)，‖V a‖²．
    """
    V = method.P["V"]
    z = V @ bits[:, y, x] + method.P["mu"]
    return V.pow(2).sum(dim=0).cpu().numpy(), float(z.pow(2).sum())


def save_fixed_example(method, bits, img, y, x, b, path):
    """1 ビットを反転した全体の復元を保存する（例示用）．

    Args:
        method: 固定長の手法．
        bits (torch.Tensor): (128, h, w)．
        img (np.ndarray): 原画像．
        y, x, b (int): 位置とビット．
        path (Path): 保存先．
    """
    flipped = bits.clone()
    flipped[b, y, x] = 1 - flipped[b, y, x]
    rec, _ = method.decode({"bits": flipped, "size": img.shape[:2]})
    Image.fromarray(rec).save(path)


def run_fixed(method, kodak, out):
    """固定長の手法の 1 ビットの反転の実験．

    Args:
        method: 固定長の手法．
        kodak (list[tuple[str, np.ndarray]]): (画像名, 画像)．
        out (Path): 保存先．
    Returns:
        pd.DataFrame: 結果．
    """
    rows = []
    for idx, (name, img) in enumerate(tqdm(kodak, leave=False, desc=method.name)):
        code = method.encode(img)
        bits = code["bits"]
        clean_round, _ = method.decode(code)
        se_clean = float(((img.astype(np.float64) - clean_round) ** 2).sum())
        rng = np.random.default_rng([SF_SEED, idx])
        ys = rng.integers(0, bits.shape[1], N_POSITIONS)
        xs = rng.integers(0, bits.shape[2], N_POSITIONS)
        for y, x in zip(ys.tolist(), xs.tolist()):
            r = fixed_position(method, bits, img, clean_round, se_clean, y, x)
            if method.name == "vpcae":
                vn, zn = vp_extra(method, bits, y, x)
                for row in r:
                    row["vnorm2"], row["znorm2"] = float(vn[row["bit"]]), zn
            rows.extend({"image": name, **row} for row in r)
        if name == EXAMPLE_IMAGE:  # 最初の位置で影響が最大のビットを反転した例
            first = pd.DataFrame(rows[-N_POSITIONS * bits.shape[0]:][:bits.shape[0]])
            b = int(first.mse_hat_tilde.idxmax() - first.index[0])
            save_fixed_example(method, bits, img, ys[0], xs[0], b, out / "single_examples" / f"{name}_worstbit.png")
    return pd.DataFrame(rows)


def run_stream(method, kodak, out):
    """可変長の手法の 1 ビットの反転の実験．

    Args:
        method: 可変長の手法．
        kodak (list[tuple[str, np.ndarray]]): (画像名, 画像)．
        out (Path): 保存先．
    Returns:
        pd.DataFrame: 結果．
    """
    rows = []
    for idx, (name, img) in enumerate(tqdm(kodak, leave=False, desc=method.name)):
        code = method.encode(img)
        clean, _ = method.decode(code)
        n_px = img.size
        se_clean = float(((img.astype(np.float64) - clean) ** 2).sum())
        n_bits = (code["end"] - code["start"]) * 8
        picks = np.random.default_rng([SF_SEED, idx, 1]).integers(0, n_bits, N_STREAM_FLIPS)
        for t, bit in enumerate(picks.tolist()):
            rec, failed = method.decode(method.flip_one(code, bit))
            se = float(((img.astype(np.float64) - rec) ** 2).sum())
            shift = (rec.astype(np.float64) - clean) ** 2
            rows.append({"image": name, "trial": t, "bit": bit, "bit_frac": bit / n_bits, "failed": failed,
                         "decoded_frac": method.last_decoded_frac,
                         "delta_psnr": psnr_from_se(se_clean, n_px) - psnr_from_se(max(se, 1e-9), n_px),
                         "mse_hat_tilde": float(shift.sum() / n_px),
                         "changed_px": int((rec != clean).any(axis=2).sum()),
                         "max_abs_diff": float(np.abs(rec.astype(np.float64) - clean).max())})
            if name == EXAMPLE_IMAGE and t < 3:
                Image.fromarray(rec).save(out / "single_examples" / f"{name}_trial{t}_bitfrac{bit / n_bits:.2f}.png")
    return pd.DataFrame(rows)


def main(argv=None):
    """全ての手法の 1 ビットの反転の実験を行う．"""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    p.add_argument("--images", type=int, default=None, help="動作確認用：先頭の画像数")
    p.add_argument("--out-root", type=Path, default=OUTPUT_ROOT)
    args = p.parse_args(argv)
    set_precision(False)
    kodak = d3.load_kodak()[:args.images]
    for name in args.methods:
        out = args.out_root / name / "0"
        if (out / "single_flip.csv").exists():
            print(f"[skip] {name}：single_flip.csv がある")
            continue
        (out / "single_examples").mkdir(parents=True, exist_ok=True)
        method = build_method(name, 0, args.out_root)
        df = (run_fixed if method.fixed else run_stream)(method, kodak, out)
        df.insert(0, "method", name)
        df.to_csv(out / "single_flip.csv", index=False)
        print(f"{name}: ΔPSNR 平均 {df.delta_psnr.mean():.4f} dB，最大 {df.delta_psnr.max():.4f} dB，"
              f"変化した画素の中央値 {df.changed_px.median():.0f}"
              + (f"，border_max の最大 {df.border_max.max():.2e}" if "border_max" in df else ""))
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
