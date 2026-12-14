"""order_018 Step 3：近似誤差と画質の関係を解釈するための補助の診断（学習なし）．

サブコマンド:
    multi_init : BCD の初期値を 5 通りに変え，空間位置ごとに最も誤差の小さい a を採用した場合と，
                 通常（初期値 1 通り）の場合の相対誤差と PSNR を検証パッチ 200 枚で比べる（探索の不足を調べる）．
    noise      : Kodak24 の特徴量 z に，VP-CAE の近似誤差と同じ大きさ（画像ごとの相対誤差が同じ）のガウスノイズを加えて
                 Decoder に入力し，VP-CAE と画質を比べる（Decoder の感度と誤差の向きの影響を調べる）．

使い方（プロジェクトのルートから，large_dt.py run の終了後）:
    .venv_pytorch/bin/python programs/ex0031_kodak_vpcae_theis_large_dt/diagnosis.py multi_init
    .venv_pytorch/bin/python programs/ex0031_kodak_vpcae_theis_large_dt/diagnosis.py noise
"""

import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import large_dt as L  # noqa: E402  （ex003 のモジュールへのパスも設定される）
from large_dt import v3  # noqa: E402
from common import ex002, set_precision  # noqa: E402
from data import latent_to_rows, load_kodak, rows_to_latent, to_tensor, valid_patches  # noqa: E402
from model import round_image  # noqa: E402

DIAG_ROOT = L.OUTPUT_ROOT / "diagnosis"
MULTI_INIT_DTS = [192, 768, 3072]
MULTI_INIT_SEEDS = [0, 1, 2, 3, 4]   # 0 は通常の推論（INFER_SEED = 0）と同じ初期値
NOISE_DTS = [16, 64, 192, 384, 768, 1536, 3072]
NOISE_SEED = 0
SEED = 0


def pattern_dir(dt, seed=SEED):
    """D̃ の V の保存先を返す（192 以下は ex003，それより大きいものは本実験）．

    Args:
        dt (int): D̃．
        seed (int): seed．
    Returns:
        Path: patterns.pt と kodak/per_image.csv を含むディレクトリ．
    """
    if dt in L.DTS:
        return L.OUTPUT_ROOT / f"vpcae_{L.ARCH}" / f"Dt{dt}" / str(seed)
    return L.EX003_OUT / f"vpcae_{L.ARCH}" / f"Dt{dt}" / str(seed)


def load_patterns(dt, device):
    """保存済みの V，μ，tol を読み込む．

    Args:
        dt (int): D̃．
        device (str): 計算デバイス．
    Returns:
        dict: V (D, D̃)，mu (D,)，tol．
    """
    d = torch.load(pattern_dir(dt) / "patterns.pt")
    return {"V": d["V"].to(device), "mu": d["mu"].to(device), "tol": d["tol"]}


@torch.no_grad()
def best_of_inits(rows, P):
    """BCD を初期値ごとに実行し，通常（初期値 seed 0）の符号と，位置ごとに誤差が最小の符号を返す．

    Args:
        rows (torch.Tensor): 特徴量 (N, D)．
        P (dict): load_patterns の戻り値．
    Returns:
        tuple[torch.Tensor, torch.Tensor, float]: 通常の A (N, D̃)，最良の A (N, D̃)，通常と異なる位置の割合．
    """
    pt = ex002("patterns")
    zc = rows - P["mu"]
    best_A, best_err, base_A = None, None, None
    for s in MULTI_INIT_SEEDS:
        A, _ = pt.encode(zc, P["V"], 0.0, P["tol"], "bernoulli", s)
        err = (zc - A @ P["V"].T).pow(2).sum(dim=1)
        if base_A is None:
            base_A, best_A, best_err = A.clone(), A.clone(), err
            continue
        better = err < best_err
        best_A[better], best_err[better] = A[better], err[better]
    return base_A, best_A, float((best_A != base_A).any(dim=1).float().mean())


@torch.no_grad()
def multi_init(device, batch=50):
    """検証パッチ 200 枚で，初期値 1 通りと 5 通りの最良の BCD を比べる．

    Args:
        device (str): 計算デバイス．
        batch (int): 1 度に処理するパッチ数．
    Returns:
        pd.DataFrame: D̃ ごとの相対誤差と PSNR．
    """
    ae = v3.load_trained_ae(L.ARCH, SEED, device)
    patches = valid_patches()
    rows_out = []
    for dt in MULTI_INIT_DTS:
        P = load_patterns(dt, device)
        acc = {"base": [0.0, []], "best": [0.0, []]}
        den, changed = 0.0, []
        for s in tqdm(range(0, len(patches), batch), leave=False, desc=f"multi_init D̃={dt}"):
            x = patches[s:s + batch].to(device)
            z = ae.encode(x)
            rows = latent_to_rows(z)
            base_A, best_A, frac = best_of_inits(rows, P)
            changed.append(frac)
            den += float((rows - P["mu"]).double().pow(2).sum())
            for key, A in (("base", base_A), ("best", best_A)):
                z_hat = v3.reconstruct_rows(A, P)
                acc[key][0] += float((rows - z_hat).double().pow(2).sum())
                x_hat = ae.decode(rows_to_latent(z_hat, z.shape)).round().clamp(0, 255)
                mse = ((x_hat - x) ** 2).flatten(1).mean(1).clamp_min(1e-10)
                acc[key][1] += (10 * torch.log10(255.0 ** 2 / mse)).tolist()
        row = {"dt": dt, "bpp": dt / 64, "n_inits": len(MULTI_INIT_SEEDS), "changed_position_ratio": float(np.mean(changed))}
        for key in ("base", "best"):
            row[f"rel_err_{key}"] = acc[key][0] / den
            row[f"psnr_{key}"] = float(np.mean(acc[key][1]))
        row["psnr_gain"] = row["psnr_best"] - row["psnr_base"]
        rows_out.append(row)
        print(json.dumps(row), flush=True)
    df = pd.DataFrame(rows_out)
    DIAG_ROOT.mkdir(parents=True, exist_ok=True)
    df.to_csv(DIAG_ROOT / "multi_init.csv", index=False)
    return df


@torch.no_grad()
def vp_rel_errs(ae, P, kodak):
    """Kodak24 の画像ごとに，VP-CAE の特徴量の相対誤差を計算する（ex003 の条件は保存していないため計算し直す）．

    Args:
        ae (torch.nn.Module): AE．
        P (dict): load_patterns の戻り値．
        kodak (list[tuple[str, np.ndarray]]): Kodak24．
    Returns:
        dict[str, float]: 画像名 → 相対誤差．
    """
    dev = next(ae.parameters()).device
    out = {}
    for name, img in tqdm(kodak, leave=False, desc="VP rel err"):
        rows = latent_to_rows(ae.encode(to_tensor(img)[0].to(dev)))
        A, _ = v3.bcd_encode(rows, P)
        out[name] = L.rel_err_centered(rows, v3.reconstruct_rows(A, P), P["mu"])
    return out


@torch.no_grad()
def noisy_reconstruction(ae, img, mu, rel_err, gen):
    """特徴量に，相対誤差が rel_err になる大きさのガウスノイズを加えて復号する．

    Args:
        ae (torch.nn.Module): AE．
        img (np.ndarray): (H,W,3) uint8．
        mu (torch.Tensor): チャネル平均 (D,)．
        rel_err (float): 目標の相対誤差 ‖e‖² / ‖z − μ‖²．
        gen (torch.Generator): ノイズの乱数生成器（CPU）．
    Returns:
        np.ndarray: 復元画像 (H,W,3) uint8．
    """
    dev = next(ae.parameters()).device
    x, (h, w) = to_tensor(img)
    z = ae.encode(x.to(dev))
    rows = latent_to_rows(z)
    e = torch.randn(rows.shape, generator=gen).to(dev)
    scale = torch.sqrt(rel_err * (rows - mu).pow(2).sum() / e.pow(2).sum())
    x_hat = ae.decode(rows_to_latent(rows + scale * e, z.shape))
    return round_image(x_hat[..., :h, :w])


def noise(device):
    """各 D̃ について，VP-CAE と同じ大きさのガウスノイズを加えた場合の Kodak24 の画質を計算する．

    Args:
        device (str): 計算デバイス．
    Returns:
        pd.DataFrame: 画像ごとの結果（diagnosis/noise_per_image.csv にも保存）．
    """
    kodak = load_kodak()
    rows = []
    with mp.get_context("fork").Pool(L.METRIC_PROCS) as pool:  # CUDA を使う前に fork する
        ae = v3.load_trained_ae(L.ARCH, SEED, device)
        for dt in NOISE_DTS:
            P = load_patterns(dt, device)
            vp = pd.read_csv(pattern_dir(dt) / "kodak" / "per_image.csv").set_index("image")
            rel = vp["rel_err"].to_dict() if "rel_err" in vp else vp_rel_errs(ae, P, kodak)
            gen = torch.Generator().manual_seed(NOISE_SEED)
            recs = [(img, noisy_reconstruction(ae, img, P["mu"], rel[name], gen))
                    for name, img in tqdm(kodak, leave=False, desc=f"noise D̃={dt}")]
            for (name, _), m in zip(kodak, pool.map(v3._metrics_job, recs)):
                rows.append({"dt": dt, "image": name, "rel_err": rel[name],
                             **{f"noise_{k}": v for k, v in m.items()},
                             **{f"vp_{k}": vp.loc[name, k] for k in ("psnr", "ssim", "msssim")}})
            df = pd.DataFrame(rows)
            print(df[df.dt == dt].drop(columns="image").mean().to_dict(), flush=True)
    DIAG_ROOT.mkdir(parents=True, exist_ok=True)
    df.to_csv(DIAG_ROOT / "noise_per_image.csv", index=False)
    df.drop(columns="image").groupby("dt").mean().to_csv(DIAG_ROOT / "noise_summary.csv")
    return df


def main(argv=None):
    """サブコマンドを実行する．"""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["multi_init", "noise"])
    args = p.parse_args(argv)
    set_precision(False)
    if args.command == "multi_init":
        multi_init("cuda")
    else:
        noise("cuda")


if __name__ == "__main__":
    main()
