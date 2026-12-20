"""order_021：5 手法の BER スイープの評価（Kodak24，BSC）．

手順（手法ごと）:
    1. 画像ごとにクリーンな画像を 1 回だけ符号化する．
    2. (BER, mask_seed) ごとに符号のビットを反転し（channel.py），復号する．受信側は反転に気付かない．
    3. 原画像 X，クリーンな復元 X̂（BER 0），反転後の復元 X̃ から指標を計算する．
       psnr / ssim / msssim : X と X̃（再現実装の metrics.py．uint8 の画像）
       mse                  : X と X̃ の MSE（0〜255 の画素値）
       mse_hat_tilde        : X̂ と X̃ の MSE（report_003 の MSE(X̂, X̃) に相当．ただし 0〜255 の画素値）
       failed               : 誤りを検出したか（可変長の手法のみ．CAE は検出後の係数を最頻値で埋め，JPEG は灰色の画像とする）
       decoded_frac         : 誤りを検出するまでに復号できた符号の割合（CAE）
       msssim_nan           : MS-SSIM が未定義（NaN）だったか．その場合 msssim は 0 とする
BER は 0，1e-5〜0.1 の 11 点．mask_seed は BER ≤ 1e-4 で 20 通り，それより大きい BER で 5 通り（channel.py）．

手法（methods.py）: vpcae（seed 0），cae（Theis，seed 0），binary_cae（seed 0〜2），bfr_cae（seed 0〜2），jpeg
VP-CAE の V は ex003 の学習特徴量（theis_seed0.pt）から ex0032 の single と同じ手順（λ = 0，c = 2/D̃，μ なし，seed 0）で学習し，
outputs/ex006_kodak_bsc_2bpp/vpcae/0/patterns.pt に保存する（保存済みなら読み込む）．

保存先: outputs/ex006_kodak_bsc_2bpp/{手法}/{seed}/
    sweep.csv（画像 × BER × mask_seed ごとの指標），summary.csv（BER ごとの平均と標準偏差），meta.json，
    examples/{画像}_ber{BER}.png（例示用の復元．mask_seed 0）
すでに sweep.csv がある手法は飛ばす．

実行例（プロジェクトのルートから）:
    .venv_pytorch/bin/python programs/ex006_kodak_bsc_2bpp/bitflip.py
    .venv_pytorch/bin/python programs/ex006_kodak_bsc_2bpp/bitflip.py --methods vpcae --images 2 --out-root /tmp/test
"""

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from channel import runs  # noqa: E402
from ext import PROJECT_ROOT, d3, set_precision, tm, v3  # noqa: E402
from methods import JPEG, VPCAE, BinaryCAE, TheisCAE  # noqa: E402

EXP_NAME = "ex006_kodak_bsc_2bpp"
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / EXP_NAME
EX003_FEATURES = PROJECT_ROOT / "outputs" / "ex003_kodak_vpcae_theis" / "features" / "theis_seed0.pt"
METHODS = ["vpcae", "cae", "binary_cae", "bfr_cae", "jpeg"]
BINARY_SEEDS = [0, 1, 2]
EXAMPLE_IMAGES = ["kodim04", "kodim23"]
EXAMPLE_BERS = [0.0, 1e-4, 1e-3, 1e-2, 0.05]
METRIC_PROCS = 14
VP_DT = 128


def load_vp_patterns(path):
    """VP-CAE の V を読み込む（無ければ学習して保存する）．

    Args:
        path (Path): patterns.pt の保存先．
    Returns:
        dict: V (96, 128)，mu（零ベクトル），tol，s，学習の情報（GPU 上）．
    """
    if path.exists():
        P = torch.load(path)
        return {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in P.items()}
    Z = torch.load(EX003_FEATURES)["Z"].cuda()  # ex003 で保存済みの学習特徴量（読み取りのみ）
    P = v3.learn(Z, VP_DT, "2/Dt", False, 0, desc="learn V")
    keep = {k: P[k] for k in ("V", "mu", "tol", "s", "train_rel_err", "iterations", "stop_reason", "used_patterns",
                              "time_sec")}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: (v.cpu() if torch.is_tensor(v) else v) for k, v in keep.items()}, path)
    return keep


def build_method(name, seed, out_root):
    """手法のインスタンスを作る．

    Args:
        name (str): 手法名．
        seed (int): seed（binary_cae と bfr_cae の学習 seed．他は 0）．
        out_root (Path): 出力のルート（未使用．V は常に OUTPUT_ROOT に保存する）．
    Returns:
        object: methods.py の手法．
    """
    if name == "vpcae":
        ae = v3.load_trained_ae("theis", 0, "cuda")
        return VPCAE(ae, load_vp_patterns(OUTPUT_ROOT / "vpcae" / "0" / "patterns.pt"))  # 動作確認でも同じ V を使う
    if name == "cae":
        return TheisCAE()
    if name == "jpeg":
        return JPEG()
    return BinaryCAE(name, seed)


def metrics_job(args):
    """並列計算用：1 つの復元の指標を計算する．

    Args:
        args (tuple): (原画像, クリーンな復元, 反転後の復元)．いずれも (H,W,3) uint8．
    Returns:
        dict: psnr，ssim，msssim，mse，mse_hat_tilde．
    """
    img, clean, rec = args
    m = tm.all_metrics(img, rec)
    m["msssim_nan"] = bool(np.isnan(m["msssim"]))  # 大きく壊れた画像では途中の値が負になり未定義（NaN）となる
    if m["msssim_nan"]:
        m["msssim"] = 0.0  # 未定義の場合は 0 とする
    m["mse"] = float(np.mean((img.astype(np.float64) - rec) ** 2))
    m["mse_hat_tilde"] = float(np.mean((clean.astype(np.float64) - rec) ** 2))
    return m


def code_bits(code):
    """反転の対象となるビット数（固定長は符号の全ビット，可変長はデータ部のビット数）．

    Args:
        code (dict): encode の戻り値．
    Returns:
        int: ビット数．
    """
    if "bits" in code:
        return int(code["bits"].numel())
    return (code["end"] - code["start"]) * 8


def sweep_image(method, idx, name, img, ex_dir):
    """1 枚の画像を全ての (BER, mask_seed) で反転・復号する．

    Args:
        method: methods.py の手法．
        idx (int): 画像の番号．
        name (str): 画像名．
        img (np.ndarray): (H,W,3) uint8．
        ex_dir (Path): 例示用の復元の保存先．
    Returns:
        tuple[list[dict], list[tuple]]: 行（指標以外），指標計算のジョブ．
    """
    code = method.encode(img)
    clean, _ = method.decode(code)
    rows, jobs = [], []
    for ber, s in runs():
        received, n_flip = method.receive(code, ber, s, idx)
        rec, failed = method.decode(received)
        if name in EXAMPLE_IMAGES and s == 0 and ber in EXAMPLE_BERS:
            Image.fromarray(rec).save(ex_dir / f"{name}_ber{ber:g}.png")
        rows.append({"image": name, "ber": ber, "mask_seed": s, "n_flipped": n_flip, "n_bits": code_bits(code),
                     "bpp": code["bpp"], "quality": code.get("quality"), "failed": failed,
                     "decoded_frac": method.last_decoded_frac})
        jobs.append((img, clean, rec))
    return rows, jobs


def summarize(df):
    """BER ごとに，画像と mask_seed にわたる平均と標準偏差を求める．

    mask_seed ごとに 24 枚の平均を取り，その mask_seed 間の平均と標準偏差を示す．

    Args:
        df (pd.DataFrame): sweep.csv の内容．
    Returns:
        pd.DataFrame: BER ごとの要約．
    """
    cols = ["psnr", "ssim", "msssim", "mse", "mse_hat_tilde", "failed", "decoded_frac", "msssim_nan", "n_flipped"]
    per_seed = df.groupby(["ber", "mask_seed"])[cols].mean().reset_index()
    out = per_seed.groupby("ber")[cols].agg(["mean", "std"])
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    return out.reset_index()


def run_method(name, seed, kodak, pool, out_root):
    """1 つの手法（と seed）の BER スイープを行い保存する．

    Args:
        name (str): 手法名．
        seed (int): seed．
        kodak (list[tuple[str, np.ndarray]]): (画像名, 画像)．
        pool (multiprocessing.Pool): 指標計算用のプロセスプール．
        out_root (Path): 出力のルート．
    Returns:
        None
    """
    out = out_root / name / str(seed)
    if (out / "sweep.csv").exists():
        print(f"[skip] {name}/{seed}：sweep.csv がある")
        return
    (out / "examples").mkdir(parents=True, exist_ok=True)
    method = build_method(name, seed, out_root)
    t0 = time.time()
    rows, pending = [], None
    for idx, (img_name, img) in enumerate(tqdm(kodak, leave=False, desc=f"{name}/{seed}")):
        r, jobs = sweep_image(method, idx, img_name, img, out / "examples")
        if pending is not None:  # 前の画像の指標計算を回収してから，次を投入する（GPU と CPU を重ねる）
            rows.extend({**a, **b} for a, b in zip(pending[0], pending[1].get()))
        pending = (r, pool.map_async(metrics_job, jobs))
    rows.extend({**a, **b} for a, b in zip(pending[0], pending[1].get()))
    df = pd.DataFrame(rows)
    df.insert(0, "seed", seed)
    df.insert(0, "method", name)
    df.to_csv(out / "sweep.csv", index=False)
    summary = summarize(df)
    summary.to_csv(out / "summary.csv", index=False)
    meta = {"order": "order_021", "method": name, "seed": seed, "n_images": len(kodak), "runs": len(runs()),
            "time_sec": time.time() - t0, "weight": str(getattr(method, "weight", "")),
            "bpp_mean": float(df[df.ber == 0].bpp.mean())}
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    clean = summary[summary.ber == 0].iloc[0]
    worst = summary.iloc[-1]
    print(f"{name}/{seed}: bpp {meta['bpp_mean']:.3f} | BER 0 PSNR {clean.psnr_mean:.2f} | "
          f"BER {worst.ber:g} PSNR {worst.psnr_mean:.2f} 失敗率 {worst.failed_mean:.2f} | {meta['time_sec'] / 60:.1f} 分")


def main(argv=None):
    """指定した手法の BER スイープを順に行う．"""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    p.add_argument("--seeds", nargs="+", type=int, default=BINARY_SEEDS, help="binary_cae，bfr_cae の学習 seed")
    p.add_argument("--images", type=int, default=None, help="動作確認用：先頭の画像数")
    p.add_argument("--out-root", type=Path, default=OUTPUT_ROOT)
    args = p.parse_args(argv)
    with mp.get_context("fork").Pool(METRIC_PROCS) as pool:  # CUDA を使う前に fork する
        set_precision(False)
        kodak = d3.load_kodak()[:args.images]
        for name in args.methods:
            for seed in (args.seeds if name in ("binary_cae", "bfr_cae") else [0]):
                run_method(name, seed, kodak, pool, args.out_root)
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
