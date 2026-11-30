"""order_013：通常 AE の学習済み Encoder で特徴量行列 Z（空間位置ごとの 128 次元ベクトル）を作る．

抽出方法:
    学習用  : DIV2K Train 0001-0700 の各画像から 128×128 のパッチを 1 枚（位置は seed 0 の一様乱数，反転なし），
              1 パッチから 16×16 = 256 本，計 179,200 本を得て，seed 0 の乱数で並べ替える．
              patterns.py は先頭から N 本（予備実験 10,000 本，主実験 100,000 本）を用いる（予備の N 本は主の部分集合）．
    held-out: DIV2K Train 0701-0800 の各画像から 2 枚（seed 1），計 51,200 本を並べ替えて先頭 20,000 本を保存する．
    Validation の特徴量は V の学習と λ の正規化に用いない．
出力: outputs/ex002_div2k_ae_binary_pattern/features/features.pt（train，heldout，抽出元），stats.json（統計量）

実行例:
    .venv_pytorch/bin/python programs/ex002_div2k_ae_binary_pattern/features.py
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import FEATURE_HELDOUT_RANGE, FEATURE_TRAIN_RANGE, latent_to_rows, list_train, sample_patches  # noqa: E402
from model import SimpleAE, load_model  # noqa: E402
from train import OUTPUT_ROOT, run_dir  # noqa: E402

PATCH = 128
N_HELDOUT = 20_000


@torch.no_grad()
def encode_patches(model, patches, device, batch=256):
    """パッチを Encoder で特徴量の行列に変換する．

    Args:
        model (SimpleAE): 通常 AE．
        patches (torch.Tensor): 形状 (P,3,128,128)．
        device (str): 計算デバイス．
        batch (int): バッチサイズ．
    Returns:
        torch.Tensor: 形状 (P*256, D)．行の順序は (パッチ, y, x)．
    """
    rows = [latent_to_rows(model.encode(patches[s:s + batch].to(device))).cpu() for s in range(0, len(patches), batch)]
    return torch.cat(rows)


def feature_stats(Z):
    """特徴量の統計量（チャネル別の平均・分散，二乗ノルムの分布）を求める．

    Args:
        Z (torch.Tensor): 形状 (N, D)．
    Returns:
        dict: n，channel_mean，channel_var，sqnorm_mean（= s），sqnorm_std，sqnorm_percentiles，sqnorm_hist．
    """
    sq = Z.double().pow(2).sum(dim=1).numpy()
    pct = [0, 1, 5, 25, 50, 75, 95, 99, 100]
    hist, edges = np.histogram(sq, bins=60)
    return {"n": int(Z.shape[0]), "channel_mean": Z.double().mean(dim=0).tolist(),
            "channel_var": Z.double().var(dim=0).tolist(), "sqnorm_mean": float(sq.mean()),
            "sqnorm_std": float(sq.std()), "sqnorm_percentiles": dict(zip(map(str, pct), np.percentile(sq, pct).tolist())),
            "sqnorm_hist": {"counts": hist.tolist(), "edges": edges.tolist()},
            "frac_negative": float((Z < 0).double().mean())}


def extract(model, files, patches_per_image, seed, device):
    """画像群からパッチを切り出して特徴量を作り，seed の乱数で並べ替える．

    Args:
        model (SimpleAE): 通常 AE．
        files (list[Path]): 画像ファイル．
        patches_per_image (int): 1 枚あたりのパッチ数．
        seed (int): 切り出し位置と並べ替えの乱数シード．
        device (str): 計算デバイス．
    Returns:
        tuple[torch.Tensor, list[dict], torch.Tensor]: 並べ替え後の特徴量 (N, D)，パッチの出所，並べ替えの添字．
    """
    patches, sources = sample_patches(files, patches_per_image, PATCH, seed)
    Z = encode_patches(model, patches, device)
    perm = torch.randperm(Z.shape[0], generator=torch.Generator().manual_seed(seed))
    return Z[perm], sources, perm


def main(argv=None):
    """学習用と held-out の特徴量を抽出して保存する．"""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", default=str(run_dir("ae", 1e-4, 32, 0) / "checkpoint_epoch100.pth"))
    p.add_argument("--out-dir", default=str(OUTPUT_ROOT / "features"))
    args = p.parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(SimpleAE, args.weights, mode="real").to(device).eval()
    files = list_train()
    Z, src, perm = extract(model, files[slice(*FEATURE_TRAIN_RANGE)], 1, 0, device)
    Zh, src_h, perm_h = extract(model, files[slice(*FEATURE_HELDOUT_RANGE)], 2, 1, device)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"train": Z, "heldout": Zh[:N_HELDOUT], "weights": args.weights,
                "train_sources": src, "heldout_sources": src_h, "train_perm": perm, "heldout_perm": perm_h[:N_HELDOUT],
                "patch": PATCH, "rows_per_patch": (PATCH // 8) ** 2}, out / "features.pt")
    stats = {"weights": args.weights, "patch": PATCH,
             "train_images": [files[FEATURE_TRAIN_RANGE[0]].name, files[FEATURE_TRAIN_RANGE[1] - 1].name],
             "heldout_images": [files[FEATURE_HELDOUT_RANGE[0]].name, files[FEATURE_HELDOUT_RANGE[1] - 1].name],
             "train_patches_per_image": 1, "heldout_patches_per_image": 2, "train_seed": 0, "heldout_seed": 1,
             "train_all": feature_stats(Z), "train_10000": feature_stats(Z[:10_000]),
             "train_100000": feature_stats(Z[:100_000]), "heldout": feature_stats(Zh[:N_HELDOUT])}
    json.dump(stats, open(out / "stats.json", "w"), indent=1)
    print(f"[features] train {tuple(Z.shape)} | held-out {tuple(Zh[:N_HELDOUT].shape)} | "
          f"s(100k) = {stats['train_100000']['sqnorm_mean']:.4f} | s(10k) = {stats['train_10000']['sqnorm_mean']:.4f}")


if __name__ == "__main__":
    main()
