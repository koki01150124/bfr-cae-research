"""order_019：End-to-End 学習の VP-CAE の図と表．

出力（outputs/ex004_div2k_vpcae_e2e/figures/）:
    fig_learning_curve.{png,pdf}   : 更新回数と PSNR（学習，検証）．2 段階の手順の検証 PSNR を破線で示す
    fig_rel_err.{png,pdf}          : 更新回数と検証パッチの相対誤差（μ なし，平均を引いたもの）
    fig_stability.{png,pdf}        : 更新回数と ‖z‖ の平均，V の列のノルム（最小，平均，最大）
    fig_ae_vs_vpcae.{png,pdf}      : 量子化なしの AE 単体と VP-CAE（2 bpp）の Kodak24 の PSNR
    fig_recon.{png,pdf}            : report_018 と同じ 3 枚，同じ拡大位置の復元画像
    table_comparison.csv           : 各手法の Kodak24 の PSNR，SSIM，MS-SSIM，相対誤差，検証パッチの PSNR

実行例（プロジェクトのルートから）:
    .venv_pytorch/bin/python programs/ex004_div2k_vpcae_e2e/figures.py
"""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ext import PROJECT_ROOT  # noqa: E402
from train import OUTPUT_ROOT, SEARCH_SPACE, run_dir  # noqa: E402

EX003 = PROJECT_ROOT / "outputs" / "ex003_kodak_vpcae_theis"
KODAK = PROJECT_ROOT / "datasets" / "raw" / "kodak"
FIG = OUTPUT_ROOT / "figures"
TWO_STAGE = OUTPUT_ROOT / "two_stage" / "Dt128" / "0"
E2E = run_dir(128, SEARCH_SPACE["beta"][0], SEARCH_SPACE["lr"][0], SEARCH_SPACE["batch_size"][0], 0)
EX003_AE = EX003 / "ae_theis" / "lr0.0001_bs32" / "0"
CROP, SCALE = 128, 2
C_E2E, C_TWO, C_AE = "#D55E00", "#0072B2", "#444444"
REFERENCE = [("AE only (ex003, no quantization)", None, 49.99), ("CAE [ours], 2.0 bpp", 2.0, 39.72),
             ("JPEG [ours], 2.0 bpp", 2.0, 37.00), ("VP-CAE with mu (ex003), 2.0 bpp", 2.0, 28.80),
             ("BFR-CAE (ex0011, BER 0), 2.0 bpp", 2.0, 23.87)]


def save(fig, stem):
    """PNG と PDF で保存する．

    Args:
        fig (matplotlib.figure.Figure): 図．
        stem (str): ファイル名（拡張子なし）．
    """
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{stem}.{ext}", dpi=200)
    plt.close(fig)


def load_log():
    """End-to-End の学習の記録を読み込む．

    Returns:
        pd.DataFrame: log.json の各列（エポックごと）．step は千回単位の列 kstep を加える．
    """
    h = pd.DataFrame(json.load(open(E2E / "log.json")))
    h["kstep"] = h["step"] / 1000
    return h


def lr_drop_kstep():
    """学習率を下げた更新回数（千回単位）を返す．

    Returns:
        float | None: 千回単位の更新回数．
    """
    drop = json.load(open(E2E / "finished.json"))["lr_drop"]
    return drop["step"] / 1000 if drop else None


def fig_learning_curve(h, two):
    """更新回数と PSNR の図．

    Args:
        h (pd.DataFrame): 学習の記録．
        two (dict): 2 段階の手順の summary.json．
    """
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(h.kstep[1:], h.train_psnr[1:], "-", color=C_E2E, alpha=0.5, label="E2E train (128x128 crops)")
    ax.plot(h.kstep, h.val_psnr, "-o", color=C_E2E, ms=3, label="E2E validation")
    ax.axhline(two["valid_patch_psnr"], color=C_TWO, ls="--", label=f"Two-stage validation ({two['valid_patch_psnr']:.2f} dB)")
    best = h.val_psnr[1:].idxmax()
    ax.plot(h.kstep[best], h.val_psnr[best], "*", color="k", ms=12, label=f"Best (epoch {int(h.epoch[best])})")
    if lr_drop_kstep():
        ax.axvline(lr_drop_kstep(), color="#999999", ls=":", label="LR 1e-4 -> 1e-5")
    ax.set_xlabel("Updates [x1000]")
    ax.set_ylabel("PSNR [dB]")
    ax.set_ylim(20, 31)
    ax.grid(color="#dddddd", lw=0.6)
    ax.legend(fontsize=8, loc="lower right")
    save(fig, "fig_learning_curve")


def fig_rel_err(h, two):
    """更新回数と相対誤差の図．

    Args:
        h (pd.DataFrame): 学習の記録．
        two (dict): 2 段階の手順の summary.json．
    """
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(h.kstep, h.val_rel_err, "-o", color=C_E2E, ms=3, label="E2E: ||z - Va||^2 / ||z||^2")
    ax.plot(h.kstep, h.val_rel_err_c, "-s", color=C_E2E, ms=3, alpha=0.5, label="E2E: ||z - Va||^2 / ||z - mean||^2")
    ax.axhline(two["valid_patch_rel_err"], color=C_TWO, ls="--",
               label=f"Two-stage: ||z - Va||^2 / ||z||^2 ({two['valid_patch_rel_err']:.3f})")
    ax.set_yscale("log")
    ax.set_xlabel("Updates [x1000]")
    ax.set_ylabel("Relative error (validation patches)")
    ax.grid(color="#dddddd", lw=0.6)
    ax.legend(fontsize=8, loc="lower right")
    save(fig, "fig_rel_err")


def fig_stability(h):
    """更新回数と ‖z‖，V の列のノルムの図．

    Args:
        h (pd.DataFrame): 学習の記録．
    """
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(h.kstep, h.val_z_norm, "-o", color=C_E2E, ms=3, label="mean ||z|| (validation)")
    ax.plot(h.kstep, h.v_norm_mean, "-", color=C_TWO, label="||v_j|| mean")
    ax.fill_between(h.kstep, h.v_norm_min, h.v_norm_max, color=C_TWO, alpha=0.2, label="||v_j|| min-max")
    ax.set_yscale("log")
    ax.set_xlabel("Updates [x1000]")
    ax.set_ylabel("Norm")
    ax.grid(color="#dddddd", lw=0.6)
    ax.legend(fontsize=8, loc="upper right")
    save(fig, "fig_stability")


def fig_ae_vs_vpcae(rows):
    """量子化なしの AE 単体と VP-CAE の Kodak24 の PSNR を並べた棒グラフ．

    Args:
        rows (list[dict]): 手法ごとの psnr_ae，psnr_vp を含む辞書．
    """
    fig, ax = plt.subplots(figsize=(5, 5))
    x = np.arange(len(rows))
    ax.bar(x - 0.2, [r["psnr_ae"] for r in rows], 0.4, color=C_AE, label="AE only (no quantization)")
    ax.bar(x + 0.2, [r["psnr_vp"] for r in rows], 0.4, color=C_E2E, label="VP-CAE (2 bpp)")
    for i, r in enumerate(rows):
        ax.text(i - 0.2, r["psnr_ae"] + 0.5, f"{r['psnr_ae']:.1f}", ha="center", fontsize=9)
        ax.text(i + 0.2, r["psnr_vp"] + 0.5, f"{r['psnr_vp']:.1f}", ha="center", fontsize=9)
    ax.set_xticks(x, [r["label"] for r in rows], fontsize=9)
    ax.set_ylim(20, 54)
    ax.set_ylabel("PSNR [dB] (Kodak24)")
    ax.grid(color="#dddddd", lw=0.6, axis="y")
    ax.legend(fontsize=8, loc="upper right")
    save(fig, "fig_ae_vs_vpcae")


def fig_recon():
    """report_018 と同じ 3 枚，同じ拡大位置で，原画像，2 段階の手順，E2E（最良，最終），ex003 の AE 単体を並べる．"""
    selection = json.load(open(EX003 / "figures" / "figure5_selection.json"))
    cols = [("Original", None), ("Two-stage", TWO_STAGE / "kodak"), ("E2E best", E2E / "eval_best" / "kodak"),
            ("E2E final", E2E / "eval_final" / "kodak"), ("AE only (ex003)", EX003_AE / "kodak_ae_only")]
    psnr = {lab: pd.read_csv(d / "per_image.csv").set_index("image")["psnr"] for lab, d in cols[1:]}
    fig, axes = plt.subplots(len(selection), len(cols), figsize=(2.4 * len(cols), 2.6 * len(selection)))
    for i, sel in enumerate(selection):
        name, (top, left) = sel["image"], sel["crop_top_left"]
        for j, (lab, d) in enumerate(cols):
            path = KODAK / f"{name}.png" if d is None else d / "recon" / f"{name}.png"
            img = Image.open(path).convert("RGB").crop((left, top, left + CROP, top + CROP))
            ax = axes[i, j]
            ax.imshow(img.resize((CROP * SCALE, CROP * SCALE), Image.NEAREST))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(lab if d is None else f"{lab}\n{psnr[lab][name]:.2f} dB", fontsize=9)
        axes[i, 0].set_ylabel(name, fontsize=9)
    save(fig, "fig_recon")


def comparison():
    """比較の表を作る．

    Returns:
        tuple[pd.DataFrame, list[dict], dict]: 表，棒グラフ用の行，2 段階の手順の summary.json．
    """
    two = json.load(open(TWO_STAGE / "summary.json"))
    rows = [{"method": lab, "bpp": b, "kodak_psnr": p, "source": "report_016 / report_018 / report_003"}
            for lab, b, p in REFERENCE]
    bars = [{"label": "Two-stage", "psnr_ae": 49.99, "psnr_vp": two["kodak"]["psnr_mean"]}]
    rows.append({"method": "VP-CAE two-stage (no mu), 2.0 bpp", "bpp": 2.0, "kodak_psnr": two["kodak"]["psnr_mean"],
                 "kodak_ssim": two["kodak"]["ssim_mean"], "kodak_msssim": two["kodak"]["msssim_mean"],
                 "kodak_rel_err": two["kodak"]["rel_err_mean"], "valid_psnr": two["valid_patch_psnr"],
                 "source": "ex004 two_stage"})
    for tag in ("best", "final"):
        s = json.load(open(E2E / f"eval_{tag}" / "summary.json"))
        a = json.load(open(E2E / f"eval_{tag}" / "ae_only.json"))
        rows.append({"method": f"VP-CAE E2E ({tag}), 2.0 bpp", "bpp": 2.0, "kodak_psnr": s["kodak"]["psnr_mean"],
                     "kodak_ssim": s["kodak"]["ssim_mean"], "kodak_msssim": s["kodak"]["msssim_mean"],
                     "kodak_rel_err": s["kodak"]["rel_err_mean"], "valid_psnr": s["valid_patch_psnr"],
                     "source": f"ex004 e2e eval_{tag}"})
        rows.append({"method": f"E2E ({tag}) AE only, no quantization", "bpp": None, "kodak_psnr": a["kodak"]["psnr_mean"],
                     "kodak_ssim": a["kodak"]["ssim_mean"], "kodak_msssim": a["kodak"]["msssim_mean"],
                     "valid_psnr": a["valid_patch_psnr"], "source": f"ex004 e2e eval_{tag}/ae_only.json"})
        bars.append({"label": f"E2E {tag}", "psnr_ae": a["kodak"]["psnr_mean"], "psnr_vp": s["kodak"]["psnr_mean"]})
    df = pd.DataFrame(rows)
    df.to_csv(FIG / "table_comparison.csv", index=False)
    return df, bars, two


def main():
    """全ての図と表を作る．"""
    FIG.mkdir(parents=True, exist_ok=True)
    h = load_log()
    df, bars, two = comparison()
    fig_learning_curve(h, two)
    fig_rel_err(h, two)
    fig_stability(h)
    fig_ae_vs_vpcae(bars)
    fig_recon()
    print(df.to_string())
    print(f"[figures] {FIG}")


if __name__ == "__main__":
    main()
