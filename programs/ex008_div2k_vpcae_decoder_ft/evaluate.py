"""order_030：追加学習の前後の VP-CAE を Kodak24 で評価する（ビット反転なし）．

ex007 の evaluate.py の符号化・復号・指標の計算をそのまま用い，Decoder の重みだけを差し替える．
    before : 追加学習の前（ex007 の VP-CAE の結果と一致することを確かめる）
    final  : 最後の重み（主の結果）
    best   : 検証 PSNR が最高の重み（参考）
保存先: {学習の保存先}/kodak_{before|final|best}/（per_image.csv，summary.json，bits/，recon/）

実行例:
    .venv_pytorch/bin/python programs/ex008_div2k_vpcae_decoder_ft/evaluate.py
"""

import argparse
import json
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ft_common import OUTPUT_ROOT, d3, ev7, set_precision  # noqa: E402
from model import load_model  # noqa: E402
from train import run_dir  # noqa: E402

WEIGHTS = {"before": None, "final": "final_model.pth", "best": "best_model.pth"}


def build_codec(rd, which, dt, seed):
    """ex007 の VPCodec を作り，Decoder を追加学習後のものに差し替える．

    Args:
        rd (Path): 学習の保存先．
        which (str): "before"，"final"，"best"．
        dt (int): D̃．
        seed (int): seed．
    Returns:
        ev7.VPCodec: 符号化器と復号器．
    """
    codec = ev7.VPCodec(seed, dt)
    if WEIGHTS[which]:
        codec.ae = load_model(weight_path=rd / WEIGHTS[which], seed=seed, dt=dt).ae.cuda().eval()
    return codec


def check_same_bits(rd, which, dt, seed, kodak):
    """送るビット列が ex007 の VP-CAE と一致すること（Encoder と V が変わっていないこと）を確かめる．

    Args:
        rd (Path): 学習の保存先．
        which (str): 重みの種類．
        dt (int): D̃．
        seed (int): seed．
        kodak (list): Kodak24．
    Returns:
        None
    """
    for name, _ in kodak:
        new = (rd / f"kodak_{which}" / "bits" / f"{name}.bin").read_bytes()
        assert new == (ev7.vp_dir(dt, seed) / "kodak" / "bits" / f"{name}.bin").read_bytes(), f"ビット列が異なる: {name}"


def main(argv=None):
    """before，final，best を評価する．"""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dt", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    ev7.OUTPUT_ROOT = OUTPUT_ROOT  # 進捗の表示名に用いる保存先の根（読み込んだモジュール内だけの変更）
    rd = run_dir(args.dt, 1e-4, 32, args.seed)
    vp7 = OUTPUT_ROOT.parent / "ex007_div2k_theis_binary_cae" / "vpcae"
    ev7.vp_dir = lambda dt, seed: vp7 / f"Dt{dt}" / str(seed)
    set_precision(False)
    kodak = d3.load_kodak()
    with mp.get_context("fork").Pool(ev7.METRIC_PROCS) as pool:
        for which, weights in WEIGHTS.items():
            codec = build_codec(rd, which, args.dt, args.seed)
            df = ev7.evaluate_kodak(codec, rd, kodak, pool, True, sub=f"kodak_{which}")
            check_same_bits(rd, which, args.dt, args.seed, kodak)
            info = {"method": "vpcae_decoder_ft", "which": which, "dt": args.dt, "seed": args.seed, "weights": weights}
            json.dump(ev7.summarize(df, info), open(rd / f"kodak_{which}" / "summary.json", "w"), indent=2, ensure_ascii=False)
            print(f"[{which}] PSNR {df.psnr.mean():.2f} dB, SSIM {df.ssim.mean():.3f}, MS-SSIM {df.msssim.mean():.3f}", flush=True)
            if which == "before":
                ref = pd.read_csv(ev7.vp_dir(args.dt, args.seed) / "kodak" / "per_image.csv")
                assert np.allclose(df.psnr, ref.psnr, atol=1e-3), "追加学習の前の結果が ex007 と一致しない"


if __name__ == "__main__":
    main()
