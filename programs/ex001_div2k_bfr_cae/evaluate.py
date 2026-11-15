"""学習済みチェックポイントを Kodak で評価する CLI（BER スイープ）．

指標（各画像で計算し，画像枚数で平均．参照実装 src/evaluate.py と同じ定義）:
    mse / psnr / ssim / ms_ssim : x と x_tilde（BER=p の反転後復元．p=0 ではクリーン復元 x_hat）の比較
    mse_hat_tilde / psnr_hat_tilde : x_hat と x_tilde の比較（MSE(Ẋ, X̃)）
    bpp : C * h * w / (H * W)
SSIM / MS-SSIM は pytorch_msssim（data_range=1，win_size=7）を用いる．
反転マスクは (mask_seed, BER) ごとに固定した乱数生成器で画像順に生成するため，同じ潜在形状のモデル間で同一となる．
Kodak（Test）はこの CLI でのみ読み込む．結果 JSON には使用したチェックポイント（last / best とそのエポック），
学習時のデータ分割，学習設定，Test の画像一覧を記録する．既存の結果ファイルは --overwrite なしでは上書きしない．

実行例:
    python programs/ex001_div2k_bfr_cae/evaluate.py --run-dir outputs/ex001_div2k_bfr_cae/cae/lc128_lr0.0001_ber0.1_bs32/0
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from pytorch_msssim import ms_ssim, ssim
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import KODAK_DIR, kodak_dataset, list_kodak  # noqa: E402
from model import BER_NORM, CAE, bpp_from_shapes, bsc, decode_with_ber, load_model  # noqa: E402
from train import git_info, per_image_mse, psnr_from_mse  # noqa: E402

DEFAULT_BER_LIST = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1]


def image_metrics(x, x_hat, x_tilde, z_hat):
    """1 枚の画像について評価指標を計算する．

    Args:
        x (torch.Tensor): 原画像．形状 (1, 3, H, W)．
        x_hat (torch.Tensor): クリーン復元．形状 (1, 3, H, W)．
        x_tilde (torch.Tensor): 反転後復元．形状 (1, 3, H, W)．
        z_hat (torch.Tensor): 二値潜在．形状 (1, C, H/8, W/8)．
    Returns:
        dict[str, float]: mse, psnr, ssim, ms_ssim, mse_hat_tilde, psnr_hat_tilde, bpp．
    """
    mse = per_image_mse(x_tilde, x)
    shift = per_image_mse(x_hat, x_tilde)
    return {
        "mse": mse.item(),
        "psnr": psnr_from_mse(mse).item(),
        "ssim": ssim(x_tilde, x, data_range=1.0, size_average=True, win_size=7).item(),
        "ms_ssim": ms_ssim(x_tilde, x, data_range=1.0, size_average=True, win_size=7).item(),
        "mse_hat_tilde": shift.item(),
        "psnr_hat_tilde": psnr_from_mse(shift).item(),
        "bpp": bpp_from_shapes(z_hat.shape, x.shape),
    }


def mask_generator(device, mask_seed, ber):
    """評価用の反転マスク乱数生成器を返す．(mask_seed, BER) が同じなら全モデルで同じマスク列となる．

    Args:
        device (torch.device | str): マスクを生成するデバイス．
        mask_seed (int): 反転マスクの乱数シード．
        ber (float): ビット反転確率．
    Returns:
        torch.Generator: 画像順にマスクを生成するための乱数生成器．
    """
    return torch.Generator(device=device).manual_seed(mask_seed * 1_000_003 + round(ber * 1e6))


def decoder_ber(ber, cond=None):
    """BER を条件とする Decoder（order_012 の C10）に与える p を決める．CAE ではこの値は用いられない．

    Args:
        ber (float): 通信路の設定 BER．
        cond (str | None): None または "true"（設定 BER をそのまま与える），"fixed:X"（常に X），
            "reverse"（BER_NORM - ber．真の BER と逆の大小関係の値）．
    Returns:
        float: Decoder に与える p．
    """
    if cond is None or cond == "true":
        return ber
    if cond.startswith("fixed:"):
        return float(cond.split(":", 1)[1])
    if cond == "reverse":
        return round(BER_NORM - ber, 10)
    raise ValueError(f"未知の条件入力の指定: {cond}")


@torch.no_grad()
def evaluate_ber(model, dataset, ber, mask_seed=0, cond=None):
    """1 つの BER でデータセット全体を評価する．

    反転マスクは cond によらず (mask_seed, ber) で決まるため，cond を変えても受信ビット列は同一である．

    Args:
        model (CAE): 評価するモデル．
        dataset (Dataset): 画像 (3, H, W) を返すデータセット．
        ber (float): ビット反転確率．
        mask_seed (int | None): 反転マスクの乱数シード．None なら大域乱数（参照実装と同じ挙動）．
        cond (str | None): C10 の反転経路の Decoder に与える p の指定（decoder_ber を参照）．クリーン経路は常に p = 0．
    Returns:
        dict: "ber"，"decoder_p"，各指標の画像平均，"per_image"（画像ごとの指標のリスト）．
    """
    model.eval()
    device = next(model.parameters()).device
    gen = None if mask_seed is None else mask_generator(device, mask_seed, ber)
    p_in = decoder_ber(ber, cond)
    per_image = []
    for i in tqdm(range(len(dataset)), leave=False, desc=f"BER={ber:g}"):
        x = dataset[i].unsqueeze(0).to(device)
        x_hat, _, z_hat = model(x)
        x_tilde = decode_with_ber(model, bsc(z_hat, ber, gen), p_in)
        per_image.append(image_metrics(x, x_hat, x_tilde, z_hat))
    summary = {k: float(np.mean([m[k] for m in per_image])) for k in per_image[0]}
    return {"ber": ber, "decoder_p": p_in, **summary, "per_image": per_image}


def evaluate_checkpoint(weight_path, latent_channels, ber_list, kodak_dir=KODAK_DIR, kodak_limit=None,
                        mask_seed=0):
    """チェックポイントを読み込み BER スイープ評価を行う．

    Args:
        weight_path (str | Path): 重みファイル．
        latent_channels (int): 潜在チャネル数．
        ber_list (list[float]): 評価する BER．
        kodak_dir (str | Path): Kodak ディレクトリ．
        kodak_limit (int | None): 使用する画像枚数．
        mask_seed (int): 反転マスクの乱数シード．
    Returns:
        list[dict]: BER ごとの evaluate_ber の結果．
    """
    model = load_model(CAE, weight_path, latent_channels=latent_channels)
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    dataset = kodak_dataset(kodak_dir, kodak_limit)
    return [evaluate_ber(model, dataset, p, mask_seed) for p in ber_list]


def checkpoint_info(run_dir, which, epoch=None):
    """評価に使うチェックポイントのパスとエポックを返す．

    Args:
        run_dir (Path): train.py の出力ディレクトリ．
        which (str): "last"，"best"，または "epoch"（checkpoint_epoch{epoch:03d}.pth）．
        epoch (int | None): which="epoch" のときのエポック．
    Returns:
        tuple[Path, dict]: 重みファイルのパス，{"which", "path", "epoch", "best_val_loss"}．
    """
    last = torch.load(run_dir / "last_checkpoint.pth", map_location="cpu", weights_only=False)
    if which == "epoch":
        weight = run_dir / f"checkpoint_epoch{epoch:03d}.pth"
        ck = torch.load(weight, map_location="cpu", weights_only=False)
        if ck["epoch"] != epoch:
            raise ValueError(f"{weight} のエポック（{ck['epoch']}）がファイル名と一致しない")
        return weight, {"which": "epoch", "path": str(weight), "epoch": ck["epoch"],
                        "best_val_loss": ck.get("best_val_loss"), "best_epoch": ck.get("best_epoch")}
    weight = run_dir / ("last_checkpoint.pth" if which == "last" else "best_model.pth")
    ep = last["epoch"] if which == "last" else last.get("best_epoch")
    return weight, {"which": which, "path": str(weight), "epoch": ep, "best_val_loss": last.get("best_val_loss"),
                    "trained_epochs": last["epoch"]}


def main(argv=None):
    """CLI のエントリポイント．run-dir 内に eval_kodak_{which}.json を保存する．"""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", type=str, required=True, help="train.py の出力ディレクトリ（config.json を含む）")
    p.add_argument("--which", choices=["last", "best", "epoch"], default="last")
    p.add_argument("--epoch", type=int, help="--which epoch のとき評価する checkpoint_epoch{NNN}.pth のエポック")
    p.add_argument("--out-name", type=str, help="結果ファイル名（省略時は eval_kodak_{which}.json，epoch なら eval_kodak_epoch{NNN}.json）")
    p.add_argument("--ber-list", nargs="+", type=float, default=DEFAULT_BER_LIST)
    p.add_argument("--kodak-dir", type=str, default=str(KODAK_DIR))
    p.add_argument("--kodak-limit", type=int)
    p.add_argument("--mask-seed", type=int, default=0)
    p.add_argument("--overwrite", action="store_true", help="既存の eval_kodak_{which}.json を上書きする")
    a = p.parse_args(argv)

    run_dir = Path(a.run_dir)
    default_name = f"eval_kodak_epoch{a.epoch:03d}.json" if a.which == "epoch" else f"eval_kodak_{a.which}.json"
    out_path = run_dir / (a.out_name or default_name)
    if out_path.exists() and not a.overwrite:
        raise FileExistsError(f"{out_path} は既に存在する．上書きする場合は --overwrite を指定すること．")
    cfg = json.load(open(run_dir / "config.json"))
    weight, ckpt = checkpoint_info(run_dir, a.which, a.epoch)
    results = evaluate_checkpoint(weight, cfg["latent_channels"], a.ber_list, a.kodak_dir, a.kodak_limit, a.mask_seed)
    out = {
        "checkpoint": ckpt,
        "method": cfg["method"],
        "latent_channels": cfg["latent_channels"],
        "protocol": cfg.get("protocol", "legacy_kodak_val"),
        "data_split": cfg.get("data_split", {"valid": "Kodak（旧プロトコル）"}),
        "test": {"dataset": "Kodak", "dir": str(a.kodak_dir),
                 "files": [f.name for f in list_kodak(a.kodak_dir, a.kodak_limit)]},
        "mask_seed": a.mask_seed,
        "ber_list": a.ber_list,
        "eval_git": git_info(),
        "train_config": cfg,
        "results": results,
    }
    with open(out_path, "w") as f:
        json.dump(out, f, indent=4, ensure_ascii=False)
    for r in results:
        print(f"BER {r['ber']:.3f} | PSNR {r['psnr']:.3f} | SSIM {r['ssim']:.4f} | MS-SSIM {r['ms_ssim']:.4f} | "
              f"MSE(x̂,x̃) {r['mse_hat_tilde']:.6f} | bpp {r['bpp']:g}")
    print(f"保存: {out_path}")


if __name__ == "__main__":
    main()
