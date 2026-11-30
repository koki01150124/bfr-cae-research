"""学習済みチェックポイントを DIV2K 公式 Validation で評価する CLI（BER スイープ．order_011 以降）．

指標は evaluate.py（Kodak 用）と同じ定義（evaluate.image_metrics：MSE，PSNR，SSIM，MS-SSIM，MSE(x_hat, x_tilde)）．
評価画像は DIV2K Validation 100 枚の，8 の倍数となる最大の中央切り出し（学習時の検証と同じ前処理）．
反転マスクは evaluate.mask_generator（mask_seed = 0，(mask_seed, BER) ごとに画像順に生成）で生成し，全モデルで同一．
学習時の検証（val_mask_seed = 1234，学習 BER のみ）とは別のマスクである．Kodak は読み込まない．

出力（run ディレクトリ内．既存のファイルは --overwrite なしでは上書きしない）:
    eval_div2k_valid_epoch{NNN}.json : BER ごとの指標の画像平均と画像ごとの値，チェックポイント，学習設定
    recon_div2k_valid_epoch{NNN}.npz : 代表画像（RECON_IMAGES）の中央 RECON_CROP 四方の復元（BER = RECON_BERS，uint8）

実行例:
    python programs/ex001_div2k_bfr_cae/evaluate_valid.py --root outputs/ex0016_div2k_bfr_cae_c9 --epoch 100 --parallel 3
"""

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import DIV2K_VALID_DIR, ImageFiles, div2k_valid_transform, list_div2k  # noqa: E402
from evaluate import DEFAULT_BER_LIST, evaluate_ber, mask_generator  # noqa: E402
from model import CAE, bsc, load_model  # noqa: E402
from train import git_info  # noqa: E402

MASK_SEED = 0
RECON_IMAGES = [0, 25, 50, 75]  # Validation の添字（0801，0826，0851，0876）
RECON_BERS = [0.0, 0.05, 0.1]
RECON_CROP = 256


def checkpoint_path(run_dir, epoch):
    """指定エポックのチェックポイントを返す（checkpoint_epoch{NNN}.pth，無ければ同エポックの last_checkpoint.pth）．

    Args:
        run_dir (Path): run ディレクトリ．
        epoch (int): エポック．
    Returns:
        Path | None: チェックポイントのパス．該当が無ければ None．
    """
    named = run_dir / f"checkpoint_epoch{epoch:03d}.pth"
    if named.exists():
        return named
    last = run_dir / "last_checkpoint.pth"
    if last.exists() and torch.load(last, map_location="cpu", weights_only=False)["epoch"] == epoch:
        return last
    return None


def _center_crop_uint8(img, size):
    """画像 (1,3,H,W) の中央 size 四方を uint8 (size,size,3) にする．"""
    _, _, h, w = img.shape
    t, l = (h - size) // 2, (w - size) // 2
    crop = img[0, :, t:t + size, l:l + size].clamp(0, 1).mul(255).round().byte()
    return crop.permute(1, 2, 0).cpu().numpy()


@torch.no_grad()
def save_reconstructions(model, dataset, path):
    """代表画像の原画像と復元（BER ごと）の中央部分を保存する．反転マスクは評価と同じ生成器の先頭から生成する．

    Args:
        model (CAE): モデル．
        dataset (ImageFiles): DIV2K Validation．
        path (Path): 保存先（.npz）．
    Returns:
        None
    """
    device = next(model.parameters()).device
    images = [i for i in RECON_IMAGES if i < len(dataset)]  # 枚数を制限した動作確認では範囲内のみ
    arrays = {}
    for ber in RECON_BERS:
        gen = mask_generator(device, MASK_SEED, ber)
        for i in range(max(images) + 1):  # 評価と同じマスク列とするため，先頭から順に生成する
            x = dataset[i].unsqueeze(0).to(device)
            _, _, z_hat = model(x)
            x_tilde = model.decode(bsc(z_hat, ber, gen))
            if i in images:
                arrays[f"ber{ber:g}_img{i}"] = _center_crop_uint8(x_tilde, RECON_CROP)
                arrays[f"orig_img{i}"] = _center_crop_uint8(x, RECON_CROP)
    np.savez_compressed(path, files=np.array([Path(dataset.files[i]).name for i in images]),
                        images=np.array(images), **arrays)


def evaluate_run(job):
    """1 つの run を評価して保存する（並列実行時の子プロセスの入口）．

    Args:
        job (tuple): (run_dir (str), epoch (int), ber_list (list[float]), val_limit (int | None), overwrite (bool))．
    Returns:
        str: 処理の結果の 1 行の要約．
    """
    run_dir, epoch, ber_list, val_limit, overwrite = job
    run_dir = Path(run_dir)
    out = run_dir / f"eval_div2k_valid_epoch{epoch:03d}.json"
    if out.exists() and not overwrite:
        return f"[skip] {out}"
    ckpt = checkpoint_path(run_dir, epoch)
    if ckpt is None:
        return f"[missing] {run_dir} epoch {epoch}"
    cfg = json.load(open(run_dir / "config.json"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(CAE, ckpt, latent_channels=cfg["latent_channels"]).to(device).eval()
    dataset = ImageFiles(list_div2k(DIV2K_VALID_DIR, "valid", val_limit), div2k_valid_transform(None))
    t0 = time.time()
    results = [evaluate_ber(model, dataset, p, MASK_SEED) for p in ber_list]
    elapsed = time.time() - t0
    save_reconstructions(model, dataset, run_dir / f"recon_div2k_valid_epoch{epoch:03d}.npz")
    summary = {"checkpoint": str(ckpt), "epoch": epoch, "mask_seed": MASK_SEED, "time_sec": elapsed,
               "dataset": {"name": "DIV2K official Validation", "num_images": len(dataset),
                           "files": [Path(f).name for f in dataset.files],
                           "preprocess": "8 の倍数となる最大の中央切り出し"},
               "train_config": {k: cfg.get(k) for k in ("method", "train_ber_max", "distill_lambda", "clean_weight",
                                                        "distill_layer", "scheduler_monitor", "seed", "epochs")},
               "git": git_info(), "results": results}
    with open(out, "w") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)
    r0, r1 = results[0], results[-1]
    return (f"[done] {run_dir} epoch {epoch} | BER {r0['ber']:g} PSNR {r0['psnr']:.3f} | "
            f"BER {r1['ber']:g} PSNR {r1['psnr']:.3f} | {elapsed:.0f} s")


def find_runs(root):
    """root 以下の run ディレクトリ（config.json を含む）を列挙する．

    Args:
        root (Path): 実験の出力ルート．
    Returns:
        list[Path]: run ディレクトリ（名前順）．
    """
    return sorted(p.parent for p in Path(root).glob("*/*/*/config.json"))


def main(argv=None):
    """root 以下の全 run を指定エポックで評価する．"""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True, help="実験の出力ルート（例: outputs/ex0016_div2k_bfr_cae_c9）")
    p.add_argument("--epoch", type=int, required=True)
    p.add_argument("--ber", nargs="+", type=float, default=DEFAULT_BER_LIST)
    p.add_argument("--val-limit", type=int)
    p.add_argument("--parallel", type=int, default=1)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args(argv)
    jobs = [(str(r), a.epoch, a.ber, a.val_limit, a.overwrite) for r in find_runs(a.root)]
    if a.parallel <= 1:
        for job in jobs:
            print(evaluate_run(job), flush=True)
        return
    with ProcessPoolExecutor(max_workers=a.parallel, mp_context=mp.get_context("spawn")) as pool:
        for msg in pool.map(evaluate_run, jobs):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
