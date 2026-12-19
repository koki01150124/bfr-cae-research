"""order_020：ノイズを加えて学習した AE で VP-CAE を作り，評価する（Step 3，Step 4）．

各条件（ρ = 0.03，0.1）の学習した AE（final_model.pth と best_model.pth）について:
    1. 学習特徴量を作る（ex003 と同じ：DIV2K Train 0001〜0700 から 1 枚 1 パッチ，並べ替えた先頭 100,000 本）．
    2. ex0032 の structure.run_condition で，2 bpp の単段の VP（Step 3）と，ex0032 で最も良かった 2 段の近似（Step 4）を学習・評価する．
    3. AE 単体（量子化なし）の Kodak24 の画質を評価する．
保存先: outputs/ex005_div2k_ae_noise/vpcae/rho{ρ}_{final,best}/{single,multistage_S2}/bpp2/0/，
       outputs/ex005_div2k_ae_noise/vpcae/rho{ρ}_{final,best}/ae_only.json，features.pt

実行例（プロジェクトのルートから）:
    .venv_pytorch/bin/python programs/ex005_div2k_ae_noise/evaluate.py
"""

import argparse
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.append(str(Path(__file__).resolve().parents[1] / "ex0032_kodak_vpcae_structure"))
from ext import d3, m3, set_precision, v3  # noqa: E402
from model import NoisyAE, load_model  # noqa: E402
from structure import run_condition  # noqa: E402
from train import OUTPUT_ROOT, SEARCH_SPACE, run_dir  # noqa: E402

CONDS = ["single", "multistage_S2"]
BPP = 2
METRIC_PROCS = 12


@torch.no_grad()
def ae_only(ae, kodak, pool):
    """AE 単体（量子化なし）の Kodak24 の PSNR，SSIM，MS-SSIM の平均．

    Args:
        ae (torch.nn.Module): AE（encode，decode を持つ）．
        kodak (list[tuple[str, np.ndarray]]): Kodak24．
        pool (multiprocessing.Pool): 指標計算用のプロセスプール．
    Returns:
        dict[str, float]: psnr_mean，ssim_mean，msssim_mean．
    """
    recs = []
    for _, img in kodak:
        x, (h, w) = d3.to_tensor(img)
        recs.append((img, m3.round_image(ae.decode(ae.encode(x.cuda()))[..., :h, :w])))
    df = pd.DataFrame(pool.map(v3._metrics_job, recs))
    return df[["psnr", "ssim", "msssim"]].mean().add_suffix("_mean").to_dict()


def evaluate_rho(rho, tag, pool, kodak, patches):
    """1 つの ρ と重み（final または best）について，特徴量を作り，各条件を評価する．

    Args:
        rho (float): ノイズの大きさ．
        tag (str): "final" または "best"．
        pool (multiprocessing.Pool): 指標計算用のプロセスプール．
        kodak (list): Kodak24．
        patches (torch.Tensor): 検証パッチ．
    """
    target = run_dir(rho, SEARCH_SPACE["lr"][0], SEARCH_SPACE["batch_size"][0], 0)
    weight = target / f"{tag}_model.pth"
    if not weight.exists():
        print(f"[skip] 重みがない: {weight}")
        return
    out = OUTPUT_ROOT / "vpcae" / f"rho{rho:g}_{tag}"
    out.mkdir(parents=True, exist_ok=True)
    ae = load_model(NoisyAE, str(weight), 0, rho=rho).cuda().eval().ae
    feat_path = out / "features.pt"
    if feat_path.exists():
        Z = torch.load(feat_path)["Z"].cuda()
    else:
        Z = v3.extract_features(ae)
        torch.save({"Z": Z.cpu(), "n_train": Z.shape[0], "patch_seed": 0, "weight": str(weight)}, feat_path)
    if not (out / "ae_only.json").exists():
        res = ae_only(ae, kodak, pool)
        json.dump(res, open(out / "ae_only.json", "w"), indent=2)
        print(f"[rho{rho:g} {tag}] AE 単体 Kodak PSNR {res['psnr_mean']:.2f}", flush=True)
    for cond in CONDS:
        run_condition(ae, Z, cond, BPP, out / cond / f"bpp{BPP}" / "0", pool, kodak, patches,
                      {"ae": str(weight), "rho": rho, "weight": tag})


def main(argv=None):
    """全ての ρ と重みについて評価する．"""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tags", nargs="+", default=["final", "best"])
    args = p.parse_args(argv)
    with mp.get_context("fork").Pool(METRIC_PROCS) as pool:  # CUDA を使う前に fork する
        set_precision(False)
        kodak, patches = d3.load_kodak(), d3.valid_patches()
        for rho in SEARCH_SPACE["rho"]:
            for tag in args.tags:
                evaluate_rho(rho, tag, pool, kodak, patches)


if __name__ == "__main__":
    main()
