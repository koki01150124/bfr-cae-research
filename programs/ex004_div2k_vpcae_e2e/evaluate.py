"""order_019：比べる基準（2 段階の手順）の作成と，End-to-End で学習した VP-CAE の評価．

サブコマンド:
    baseline : 先輩の定式化どおりの 2 段階の手順．ex003 の AE（Theis 構造，seed 0，1,000,000 更新）の学習特徴量から，
               チャネル平均 μ を用いずに D̃ = 128 の V を学習し（ex003 の v3.learn，center=False），評価する．
    e2e      : End-to-End で学習した VP-CAE（final_model.pth と best_model.pth）を評価する．
    ae_only  : End-to-End で学習した Encoder と Decoder を，量子化せずに（z をそのまま Decoder に入れて）Kodak24 と
               検証パッチで評価する（AE 自体の画質の上限を確かめる診断）．
               BCD の許容誤差の基準 s は，学習後の Encoder で特徴量のパッチ（DIV2K Train 0001〜0700，1 枚 1 個）を
               符号化した ‖z‖² の平均とする（ex003 では学習特徴量の ‖z − μ‖² の平均）．
評価（ex003，ex0031 と同じ）: Kodak24 の PSNR，SSIM，MS-SSIM（再現実装の metrics.py），bpp，相対誤差 ‖z − V a‖² / ‖z‖²．
    符号はビット列のファイルに書いて読み戻して復号する．検証パッチ 200 枚の PSNR と相対誤差．数値精度は FP32．
保存先:
    outputs/ex004_div2k_vpcae_e2e/two_stage/Dt128/0/（patterns.pt，history.json，summary.json，kodak/）
    outputs/ex004_div2k_vpcae_e2e/e2e/Dt128_beta0.25_lr0.0001_bs32/0/eval_{final,best}/（summary.json，kodak/）

実行例（プロジェクトのルートから）:
    .venv_pytorch/bin/python programs/ex004_div2k_vpcae_e2e/evaluate.py baseline
    .venv_pytorch/bin/python programs/ex004_div2k_vpcae_e2e/evaluate.py e2e
    .venv_pytorch/bin/python programs/ex004_div2k_vpcae_e2e/evaluate.py ae_only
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
from data import feature_patches, latent_to_rows, load_kodak, valid_patches  # noqa: E402
from ext import L, d3, m3, set_precision, v3  # noqa: E402
from model import LATENT_CHANNELS, VPCAE, load_model  # noqa: E402
from train import OUTPUT_ROOT, SEARCH_SPACE, run_dir  # noqa: E402

DT = 128
SEED = 0
METRIC_PROCS = 12


def summarize(df, extra):
    """Kodak24 の画像ごとの結果を要約する．

    Args:
        df (pd.DataFrame): L.evaluate_kodak の戻り値．
        extra (dict): 要約に加える値．
    Returns:
        dict: 平均（psnr，ssim，msssim，bpp，rel_err）と BCD の時間・走査回数の中央値を含む要約．
    """
    return {**extra, "kodak": {**df[["psnr", "ssim", "msssim", "bpp", "rel_err"]].mean().add_suffix("_mean").to_dict(),
                               "time_bcd_median": float(df["time_bcd"].median()),
                               "sweeps_median": float(df["sweeps"].median())}}


@torch.no_grad()
def feature_rel_err(ae, P, batch=64):
    """特徴量のパッチ（DIV2K Train 0001〜0700）の相対誤差 ‖Z − A Vᵀ‖² / ‖Z‖² と，‖z‖² の平均 s を求める．

    Args:
        ae (torch.nn.Module): AE（encode を持つ）．
        P (dict | None): V，mu，tol．None なら s だけを求める．
        batch (int): バッチサイズ．
    Returns:
        tuple[float, float | None]: s，相対誤差（P が None なら None）．
    """
    patches, _ = feature_patches(0)
    rows = v3.encode_rows(ae, patches, batch)
    s = rows.double().pow(2).sum(dim=1).mean().item()
    if P is None:
        return s, None
    A, _ = v3.bcd_encode(rows, P)
    return s, float((rows - v3.reconstruct_rows(A, P)).double().pow(2).sum() / rows.double().pow(2).sum())


def evaluate(ae, P, out, pool, extra):
    """Kodak24 と検証パッチで評価し，summary.json を保存する．

    Args:
        ae (torch.nn.Module): AE．
        P (dict): V，mu，tol．
        out (Path): 保存先．
        pool (multiprocessing.Pool): 指標計算用のプロセスプール．
        extra (dict): 要約に加える値．
    Returns:
        dict: 要約．
    """
    df = L.evaluate_kodak(ae, P, load_kodak(), out / "kodak", pool)
    patches = valid_patches()
    summary = summarize(df, {**extra, "valid_patch_psnr": v3.patch_psnr(ae, P, patches),
                             "valid_patch_rel_err": L.valid_rel_err(ae, P, patches)})
    json.dump(summary, open(out / "summary.json", "w"), indent=2)
    k = summary["kodak"]
    print(f"[{out}] Kodak PSNR {k['psnr_mean']:.2f} SSIM {k['ssim_mean']:.4f} MS-SSIM {k['msssim_mean']:.4f} "
          f"bpp {k['bpp_mean']:.3f} rel {k['rel_err_mean']:.4f} | valid PSNR {summary['valid_patch_psnr']:.2f}", flush=True)
    return summary


def baseline(pool):
    """2 段階の手順（ex003 の AE の後に μ なしで V を学習）を作って評価する．

    Args:
        pool (multiprocessing.Pool): 指標計算用のプロセスプール．
    """
    out = OUTPUT_ROOT / "two_stage" / f"Dt{DT}" / str(SEED)
    out.mkdir(parents=True, exist_ok=True)
    ae = v3.load_trained_ae("theis", SEED, "cuda")
    Z = v3.features_for(ae, f"theis_seed{SEED}", "cuda")  # ex003 で保存済みの学習特徴量を読む
    P = v3.learn(Z, DT, "2/Dt", False, SEED, desc=f"two-stage D̃={DT}")
    torch.save({"V": P["V"].cpu(), "mu": P["mu"].cpu(), "tol": P["tol"], "s": P["s"]}, out / "patterns.pt")
    json.dump(P["history"], open(out / "history.json", "w"), indent=1)
    extra = {"method": "two_stage", "dt": DT, "seed": SEED, "center": False, "c": "2/Dt", "bpp": DT / 64,
             "train_rel_err": P["train_rel_err"], "used_patterns": P["used_patterns"], "iterations": P["iterations"],
             "stop_reason": P["stop_reason"], "time_learn_sec": P["time_sec"], "s": P["s"], "tol": P["tol"],
             "ae": "ex003 ae_theis seed 0 final_model.pth"}
    evaluate(ae, P, out, pool, extra)


def e2e(pool):
    """End-to-End で学習した VP-CAE（最終と最良の重み）を評価する．

    Args:
        pool (multiprocessing.Pool): 指標計算用のプロセスプール．
    """
    target = run_dir(DT, SEARCH_SPACE["beta"][0], SEARCH_SPACE["lr"][0], SEARCH_SPACE["batch_size"][0], SEED)
    for tag in ("final", "best"):
        weight = target / f"{tag}_model.pth"
        if not weight.exists():
            print(f"[skip] 重みがない: {weight}")
            continue
        model = load_model(VPCAE, str(weight), SEED, latent_channels=LATENT_CHANNELS, num_patterns=DT).cuda().eval()
        s, _ = feature_rel_err(model.ae, None)
        P = model.as_vpcae_params(s)
        _, train_rel = feature_rel_err(model.ae, P)
        out = target / f"eval_{tag}"
        out.mkdir(parents=True, exist_ok=True)
        torch.save({"V": P["V"].cpu(), "mu": P["mu"].cpu(), "tol": P["tol"], "s": s}, out / "patterns.pt")
        evaluate(model.ae, P, out, pool, {"method": "e2e", "weight": tag, "dt": DT, "seed": SEED, "bpp": DT / 64,
                                          "train_rel_err": train_rel, "s": s, "tol": P["tol"]})


@torch.no_grad()
def ae_only(pool):
    """End-to-End で学習した AE を量子化なしで評価し，eval_{final,best}/ae_only.json に保存する．

    Args:
        pool (multiprocessing.Pool): 指標計算用のプロセスプール．
    """
    target = run_dir(DT, SEARCH_SPACE["beta"][0], SEARCH_SPACE["lr"][0], SEARCH_SPACE["batch_size"][0], SEED)
    kodak, patches = load_kodak(), valid_patches()
    for tag in ("final", "best"):
        model = load_model(VPCAE, str(target / f"{tag}_model.pth"), SEED, latent_channels=LATENT_CHANNELS,
                           num_patterns=DT).cuda().eval()
        recs = []
        for _, img in kodak:
            x, (h, w) = d3.to_tensor(img)
            x_hat = model.ae.decode(model.ae.encode(x.cuda()))
            recs.append((img, m3.round_image(x_hat[..., :h, :w])))
        df = pd.DataFrame([{"image": name, **m} for (name, _), m in zip(kodak, pool.map(v3._metrics_job, recs))])
        out = target / f"eval_{tag}"
        out.mkdir(parents=True, exist_ok=True)
        df.to_csv(out / "ae_only_per_image.csv", index=False)
        res = {"weight": tag, "kodak": df[["psnr", "ssim", "msssim"]].mean().add_suffix("_mean").to_dict(),
               "valid_patch_psnr": v3.patch_psnr(model.ae, None, patches)}
        json.dump(res, open(out / "ae_only.json", "w"), indent=2)
        print(f"[{tag}] AE 単体（量子化なし）Kodak PSNR {res['kodak']['psnr_mean']:.2f} SSIM {res['kodak']['ssim_mean']:.4f} "
              f"MS-SSIM {res['kodak']['msssim_mean']:.4f} | valid PSNR {res['valid_patch_psnr']:.2f}", flush=True)


def main(argv=None):
    """サブコマンドを実行する．"""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["baseline", "e2e", "ae_only"])
    args = p.parse_args(argv)
    with mp.get_context("fork").Pool(METRIC_PROCS) as pool:  # CUDA を使う前に fork する
        set_precision(False)
        {"baseline": baseline, "e2e": e2e, "ae_only": ae_only}[args.command](pool)


if __name__ == "__main__":
    main()
