"""order_020：ex003 の AE を固定したまま，特徴量の表し方を変えた VP-CAE と固定長のスカラー量子化を評価する（ex0032）．

条件（2 bpp = 1 位置 128 ビット，1 bpp = 64 ビット．括弧内は 2 bpp の場合）:
    sq          : 固定長のスカラー量子化（主成分への回転，貪欲法のビット配分，Lloyd-Max 量子化）
    single      : 単段の VP（D̃ = 128）
    multistage_S2: 2 段 × 64 ビット
    multistage_S4: 4 段 × 32 ビット
    split_G4    : 主成分に回転し，4 組（第 1〜8，9〜24，25〜48，49〜96 成分）に分けて組ごとに単段の VP
    split_G4_S2 : split_G4 の各組を 2 段で近似
AE は ex003 の Theis 構造（seed 0，1,000,000 更新）．学習特徴量は ex003 で保存済みの theis_seed0.pt（100,000 本）を読む．
評価: Kodak24（PSNR，SSIM，MS-SSIM．符号はビット列のファイルに書いて読み戻して復号），検証パッチ 200 枚の PSNR，
    相対誤差 ‖z − ẑ‖² / ‖z‖²（学習特徴量，検証パッチ，Kodak24）．数値精度は FP32．
保存先: outputs/ex0032_kodak_vpcae_structure/{条件}/bpp{1,2}/0/（codec.pt，summary.json，kodak/per_image.csv，kodak/recon/）

本ファイルの関数は ex005 からも用いる（別の AE と学習特徴量に同じ条件を適用する）．

実行例（プロジェクトのルートから）:
    .venv_pytorch/bin/python programs/ex0032_kodak_vpcae_structure/structure.py
    .venv_pytorch/bin/python programs/ex0032_kodak_vpcae_structure/structure.py --conds sq single --bpps 2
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
from ext import PROJECT_ROOT, d3, m3, set_precision, v3  # noqa: E402
from vpcodecs import MultiStageCodec, ScalarQuantCodec, SplitCodec, VPCodec  # noqa: E402

EXP_NAME = "ex0032_kodak_vpcae_structure"
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / EXP_NAME
EX003_FEATURES = PROJECT_ROOT / "outputs" / "ex003_kodak_vpcae_theis" / "features" / "theis_seed0.pt"
CONDS = ["sq", "single", "multistage_S2", "multistage_S4", "split_G4", "split_G4_S2"]
BPPS = [2, 1]
SPLIT_BOUNDARIES = [0, 8, 24, 48, 96]
METRIC_PROCS = 12


def make_codec(cond, bpp):
    """条件名と bpp から符号化器を作る．

    Args:
        cond (str): 条件名（CONDS のいずれか）．
        bpp (int): 1 または 2．
    Returns:
        符号化器（vpcodecs のクラス）．
    """
    bits = 64 * bpp
    return {"sq": lambda: ScalarQuantCodec(bits),
            "single": lambda: VPCodec(bits),
            "multistage_S2": lambda: MultiStageCodec([bits // 2] * 2),
            "multistage_S4": lambda: MultiStageCodec([bits // 4] * 4),
            "split_G4": lambda: SplitCodec(bits, SPLIT_BOUNDARIES, 1),
            "split_G4_S2": lambda: SplitCodec(bits, SPLIT_BOUNDARIES, 2)}[cond]()


def rel_err(z, z_hat):
    """相対誤差 ‖z − ẑ‖² / ‖z‖²．

    Args:
        z, z_hat (torch.Tensor): (N, D)．
    Returns:
        float: 相対誤差．
    """
    return float((z - z_hat).double().pow(2).sum() / z.double().pow(2).sum())


@torch.no_grad()
def code_image(ae, codec, img, tmp_path):
    """1 枚の画像を符号化し，ビット列のファイルに書いて読み戻して復号する．

    Args:
        ae (torch.nn.Module): AE（encode，decode を持つ，GPU 上）．
        codec: 符号化器．
        img (np.ndarray): (H,W,3) uint8．
        tmp_path (Path): ビット列の一時ファイル．
    Returns:
        dict: rec（(H,W,3) uint8），bpp，rel_err，time_encode（符号化器の時間），sweeps．
    """
    x, (h, w) = d3.to_tensor(img)
    z = ae.encode(x.cuda())
    rows = d3.latent_to_rows(z)
    v3.sync()
    t0 = time.perf_counter()
    bits, st = codec.encode(rows)
    v3.sync()
    t_enc = time.perf_counter() - t0
    nbytes = v3.write_bits(bits, tmp_path)
    dec = v3.read_bits(tmp_path, tuple(bits.shape)).cuda()
    tmp_path.unlink()
    if not torch.equal(dec, bits):
        raise RuntimeError("読み戻した符号が一致しない")
    z_hat = codec.decode(dec)
    x_hat = ae.decode(d3.rows_to_latent(z_hat, z.shape))
    return {"rec": m3.round_image(x_hat[..., :h, :w]), "bpp": nbytes * 8 / (h * w), "rel_err": rel_err(rows, z_hat),
            "time_encode": t_enc, "sweeps": st["sweeps"]}


def evaluate_kodak(ae, codec, images, out_dir, pool):
    """Kodak24 を符号化・復号して指標を計算し，復元画像と per_image.csv を保存する．

    Args:
        ae (torch.nn.Module): AE．
        codec: 符号化器．
        images (list[tuple[str, np.ndarray]]): (画像名, 画像)．
        out_dir (Path): 保存先．
        pool (multiprocessing.Pool): 指標計算用のプロセスプール．
    Returns:
        pd.DataFrame: 画像ごとの結果．
    """
    (out_dir / "recon").mkdir(parents=True, exist_ok=True)
    tmp = Path(f"/tmp/ex0032_bits_{os.getpid()}.bin")
    rows, recs = [], []
    for name, img in tqdm(images, leave=False, desc=out_dir.parent.name):
        r = code_image(ae, codec, img, tmp)
        Image.fromarray(r["rec"]).save(out_dir / "recon" / f"{name}.png")
        recs.append((img, r.pop("rec")))
        rows.append({"image": name, **r})
    for row, m in zip(rows, pool.map(v3._metrics_job, recs)):
        row.update(m)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "per_image.csv", index=False)
    return df


@torch.no_grad()
def evaluate_valid(ae, codec, patches, batch=50):
    """検証パッチの PSNR と相対誤差を計算する．

    Args:
        ae (torch.nn.Module): AE．
        codec: 符号化器．
        patches (torch.Tensor): (200,3,128,128)，0〜255．
        batch (int): バッチサイズ．
    Returns:
        tuple[float, float]: PSNR の平均（0〜255 にクリップし整数に丸めた復元画像），相対誤差．
    """
    vals, num, den = [], 0.0, 0.0
    for s in range(0, len(patches), batch):
        x = patches[s:s + batch].cuda()
        z = ae.encode(x)
        rows = d3.latent_to_rows(z)
        z_hat = codec.decode(codec.encode(rows)[0])
        num += float((rows - z_hat).double().pow(2).sum())
        den += float(rows.double().pow(2).sum())
        x_hat = ae.decode(d3.rows_to_latent(z_hat, z.shape)).round().clamp(0, 255)
        mse = ((x_hat - x) ** 2).flatten(1).mean(1).clamp_min(1e-10)
        vals += (10 * torch.log10(255.0 ** 2 / mse)).tolist()
    return float(np.mean(vals)), num / den


def run_condition(ae, Z, cond, bpp, out, pool, kodak, patches, extra=None):
    """1 条件の符号化器を学習して評価し，summary.json を保存する．summary.json があれば読むだけにする．

    Args:
        ae (torch.nn.Module): AE．
        Z (torch.Tensor): 学習特徴量 (N, D)（GPU）．
        cond (str): 条件名．
        bpp (int): 1 または 2．
        out (Path): 保存先．
        pool (multiprocessing.Pool): 指標計算用のプロセスプール．
        kodak (list): Kodak24．
        patches (torch.Tensor): 検証パッチ．
        extra (dict | None): summary に加える値．
    Returns:
        dict: 要約．
    """
    if (out / "summary.json").exists():
        print(f"[skip] 評価済み: {out}")
        return json.load(open(out / "summary.json"))
    out.mkdir(parents=True, exist_ok=True)
    codec = make_codec(cond, bpp)
    t0 = time.time()
    Z_hat = codec.fit(Z, desc=f"{cond} {bpp}bpp")
    t_fit = time.time() - t0
    torch.save(codec, out / "codec.pt")
    df = evaluate_kodak(ae, codec, kodak, out / "kodak", pool)
    v_psnr, v_rel = evaluate_valid(ae, codec, patches)
    summary = {**(extra or {}), "cond": cond, "bpp_target": bpp, "bits_per_position": codec.bits_per_position,
               "train_rel_err": rel_err(Z, Z_hat), "valid_patch_psnr": v_psnr, "valid_patch_rel_err": v_rel,
               "time_fit_sec": t_fit, "codec_info": codec.info,
               "kodak": {**df[["psnr", "ssim", "msssim", "bpp", "rel_err"]].mean().add_suffix("_mean").to_dict(),
                         "time_encode_median": float(df["time_encode"].median()),
                         "sweeps_median": float(df["sweeps"].median())}}
    json.dump(summary, open(out / "summary.json", "w"), indent=2, default=float)
    k = summary["kodak"]
    print(f"[{cond} {bpp}bpp] Kodak PSNR {k['psnr_mean']:.2f} SSIM {k['ssim_mean']:.4f} MS-SSIM {k['msssim_mean']:.4f} "
          f"bpp {k['bpp_mean']:.3f} rel {k['rel_err_mean']:.4f} | train rel {summary['train_rel_err']:.4f} | "
          f"valid PSNR {v_psnr:.2f} | fit {t_fit:.0f}s", flush=True)
    return summary


def main(argv=None):
    """ex003 の AE を固定して，全ての条件を評価する．"""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--conds", nargs="+", default=CONDS, choices=CONDS)
    p.add_argument("--bpps", nargs="+", type=int, default=BPPS)
    args = p.parse_args(argv)
    with mp.get_context("fork").Pool(METRIC_PROCS) as pool:  # CUDA を使う前に fork する
        set_precision(False)
        ae = v3.load_trained_ae("theis", 0, "cuda")
        Z = torch.load(EX003_FEATURES)["Z"].cuda()  # ex003 で保存済みの学習特徴量（読み取りのみ）
        kodak, patches = d3.load_kodak(), d3.valid_patches()
        for bpp in args.bpps:
            for cond in args.conds:
                run_condition(ae, Z, cond, bpp, OUTPUT_ROOT / cond / f"bpp{bpp}" / "0", pool, kodak, patches,
                              {"ae": "ex003 ae_theis seed 0 final_model.pth"})


if __name__ == "__main__":
    main()
