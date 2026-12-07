"""order_016 の Step 1：再現実装の評価との一致の確認と，JPEG / JPEG 2000 の目標 bpp での符号化．

確認する内容（結果は outputs/ex003_kodak_vpcae_theis/checks/verify_reproduction.json）:
    1. 再現 CAE（α = 0.05，96 ch，基本設定）の保存済み復元画像から計算した PSNR，SSIM，MS-SSIM が，
       再現実装の per_image.csv と一致する（指標の実装が同じであることの確認）．
    2. 再現実装の baselines.py の符号化器と設定で JPEG（品質 10，50，90）と JPEG 2000（目標 0.25，1.0，2.0 bpp）を
       符号化し直した bpp と指標が，再現実装の per_image.csv と一致する．
目標 bpp での符号化（復元画像の比較に用いる）:
    jpeg_at，jp2_at は，数えた bpp（ヘッダを除く，再現実装と同じ数え方）が目標を超えない最大の設定を探す．

実行例:
    .venv_pytorch/bin/python programs/ex003_kodak_vpcae_theis/baselines_check.py
"""

import json
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUTPUT_ROOT, THEIS_OUT, theis  # noqa: E402
from data import load_kodak  # noqa: E402

CAE_CHECK = ("0.05_96", "base")
JPEG_CHECK = [10, 50, 90]
JP2_CHECK = [0.25, 1.0, 2.0]
TOL = {"bpp": 1e-9, "psnr": 1e-6, "ssim": 1e-6, "msssim": 1e-6}
JP2_SEARCH_STEPS = 30


def jpeg_at(img, target_bpp):
    """JPEG（4:2:0，optimized）で，bpp が目標を超えない最大の品質を探して符号化する．

    Args:
        img (np.ndarray): (H,W,3) uint8．
        target_bpp (float): 目標 bpp（ヘッダを除く数え方）．
    Returns:
        dict | None: rec（復元画像），bpp，setting（品質）．目標以下にできない場合は None．
    """
    bl, best = theis("baselines"), None
    pixels = img.shape[0] * img.shape[1]
    for q in range(1, 101):
        rec, counted, _ = bl._jpeg(img, q)
        bpp = counted * 8 / pixels
        if bpp <= target_bpp and (best is None or bpp > best["bpp"]):
            best = {"rec": rec, "bpp": bpp, "setting": q}
    return best


def jp2_at(img, target_bpp):
    """JPEG 2000 で，bpp が目標を超えない最大の bpp になるよう目標レートを二分探索して符号化する．

    Args:
        img (np.ndarray): (H,W,3) uint8．
        target_bpp (float): 目標 bpp（SOD 以降のタイルデータの数え方）．
    Returns:
        dict | None: rec，bpp，setting（符号化器に与えたファイル全体の目標 bpp）．見つからない場合は None．
    """
    bl, best = theis("baselines"), None
    pixels = img.shape[0] * img.shape[1]
    lo, hi = target_bpp * 0.5, target_bpp * 1.5
    for _ in range(JP2_SEARCH_STEPS):
        mid = (lo + hi) / 2
        rec, counted, _ = bl._jp2(img, mid)
        bpp = counted * 8 / pixels
        if bpp <= target_bpp:
            if best is None or bpp > best["bpp"]:
                best = {"rec": rec, "bpp": bpp, "setting": mid}
            lo = mid
        else:
            hi = mid
    return best


def _check_cae(name_img):
    """保存済みの再現 CAE の復元画像の指標を計算する．

    Args:
        name_img (tuple[str, np.ndarray]): (画像名, 原画像)．
    Returns:
        dict: image と指標．
    """
    name, img = name_img
    rec = np.asarray(Image.open(THEIS_OUT / "CAE" / CAE_CHECK[0] / "0" / "kodak" / "reconstructions" / CAE_CHECK[1]
                                / f"{name}.png").convert("RGB"))
    return {"image": name, **theis("metrics").all_metrics(img, rec)}


def _check_codec(args):
    """JPEG / JPEG 2000 を符号化し直して bpp と指標を計算する．

    Args:
        args (tuple): (方式 "JPEG" / "JPEG2000", 設定, 画像名, 原画像)．
    Returns:
        dict: method，setting，image，bpp，指標．
    """
    method, setting, name, img = args
    bl = theis("baselines")
    rec, counted, _ = (bl._jpeg if method == "JPEG" else bl._jp2)(img, setting)
    return {"method": method, "setting": setting, "image": name, "bpp": counted * 8 / (img.shape[0] * img.shape[1]),
            **theis("metrics").all_metrics(img, rec)}


def max_abs_diff(ours, ref, keys, cols):
    """2 つの表を keys で結合し，列ごとの差の絶対値の最大を返す．

    Args:
        ours (pd.DataFrame): 今回計算した値．
        ref (pd.DataFrame): 再現実装の値．
        keys (list[str]): 結合に用いる列．
        cols (list[str]): 比べる列．
    Returns:
        dict[str, float]: 列ごとの最大の差と，結合できた行数（"rows"）．
    """
    m = ours.merge(ref, on=keys, suffixes=("", "_ref"))
    return {"rows": len(m), **{c: float((m[c] - m[f"{c}_ref"]).abs().max()) for c in cols}}


def main():
    """一致の確認を行い，結果を保存する．"""
    images = load_kodak()
    out = OUTPUT_ROOT / "checks"
    out.mkdir(parents=True, exist_ok=True)
    with mp.get_context("fork").Pool(12) as pool:
        cae = pd.DataFrame(pool.map(_check_cae, images))
        jobs = [("JPEG", q, n, im) for q in JPEG_CHECK for n, im in images] + \
               [("JPEG2000", b, n, im) for b in JP2_CHECK for n, im in images]
        codec = pd.DataFrame(pool.map(_check_codec, jobs))
    ref_cae = pd.read_csv(THEIS_OUT / "CAE" / CAE_CHECK[0] / "0" / "kodak" / "per_image.csv")
    ref_cae = ref_cae[ref_cae.setting == CAE_CHECK[1]]
    result = {"cae_metrics": max_abs_diff(cae, ref_cae, ["image"], ["psnr", "ssim", "msssim"])}
    for method in ["JPEG", "JPEG2000"]:
        ref = pd.read_csv(THEIS_OUT / "baselines" / method / "per_image.csv")
        result[method] = max_abs_diff(codec[codec.method == method].drop(columns="method"), ref, ["image", "setting"],
                                      ["bpp", "psnr", "ssim", "msssim"])
    result["ok"] = all(v[c] <= TOL[c] for v in result.values() if isinstance(v, dict) for c in v if c in TOL) and \
        result["cae_metrics"]["rows"] == 24 and all(result[m]["rows"] == 72 for m in ["JPEG", "JPEG2000"])
    json.dump(result, open(out / "verify_reproduction.json", "w"), indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
