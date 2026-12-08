"""order_017：学習していない種類の画像での評価結果の図と表を作る（ood_eval.py の後に実行）．

図（outputs/ex003_kodak_vpcae_theis/ood/figures/）:
    ood_rd.{png,pdf}       : セットごとの PSNR / SSIM / MS-SSIM とビットレート（VP-CAE は線，AE 単体は破線の水平線．3 seed の平均 ± 標準偏差）
    ood_relerr.{png,pdf}   : セットごとの特徴量の近似の相対誤差とビットレート
    ood_examples.{png,pdf} : セットごとに 1 枚（seed 0 の Theis 構造の AE 単体の PSNR が中央値の画像）の中央 128×128 の拡大
表: ood_table.csv（セット × 構造 × 条件の PSNR，SSIM，MS-SSIM，相対誤差，Kodak24 との差）

実行例:
    .venv_pytorch/bin/python programs/ex003_kodak_vpcae_theis/ood_figures.py
"""

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ood_eval import DTS, OUT, load_set  # noqa: E402

FIG = OUT / "figures"
SET_LABEL = {"kodak": "Kodak24 (photo)", "scid": "SCID (screen)", "shapes": "Shapes (synthetic)",
             "synla": "SYNLA+ (line art)", "noise": "Random pixels (synthetic)"}
ARCH = {"3layer": ("3-layer", "#CC79A7"), "theis": ("Theis arch.", "#009E73")}
CROP = 128
EX_COLS = [("orig", None, "Original"), ("3layer", "ae_only", "AE (3-layer)"), ("theis", "ae_only", "AE (Theis)"),
           ("3layer", "Dt64", "VP-CAE (3-layer)\n1.0 bpp"), ("theis", "Dt64", "VP-CAE (Theis)\n1.0 bpp"),
           ("theis", "Dt128", "VP-CAE (Theis)\n2.0 bpp")]


def present_sets(summ):
    """要約にあるセットを表示順に返す．"""
    return [s for s in SET_LABEL if s in set(summ["set"])]


def fig_rd(summ):
    """セットごとのレート・歪みの図．"""
    sets = present_sets(summ)
    metrics = [("psnr", "PSNR [dB]"), ("ssim", "SSIM"), ("msssim", "MS-SSIM")]
    fig, axes = plt.subplots(len(metrics), len(sets), figsize=(4.2 * len(sets), 3.4 * len(metrics)), squeeze=False)
    for j, s in enumerate(sets):
        for i, (m, label) in enumerate(metrics):
            ax = axes[i][j]
            for arch, (name, color) in ARCH.items():
                g = summ[(summ.set == s) & (summ.arch == arch)]
                vp = g[g.condition != "ae_only"].assign(bpp=lambda d: d.condition.str[2:].astype(int) / 64).sort_values("bpp")
                ax.errorbar(vp.bpp, vp[f"{m}_mean"], yerr=vp[f"{m}_std"], fmt="-o", color=color, ms=4, capsize=2,
                            label=f"VP-CAE ({name})")
                ae = g[g.condition == "ae_only"]
                ax.axhline(float(ae[f"{m}_mean"].iloc[0]), ls="--", color=color, lw=1.2, label=f"AE only ({name})")
            ax.set_xticks([d / 64 for d in DTS])
            ax.grid(color="#dddddd", lw=0.6)
            if i == 0:
                ax.set_title(SET_LABEL[s])
            if i == len(metrics) - 1:
                ax.set_xlabel("Bit rate [bpp]")
            if j == 0:
                ax.set_ylabel(label)
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"ood_rd.{ext}", dpi=170)
    plt.close(fig)


def fig_relerr(summ):
    """セットごとの近似の相対誤差の図．"""
    sets = present_sets(summ)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, (arch, (name, _)) in zip(axes, ARCH.items()):
        for s in sets:
            g = summ[(summ.set == s) & (summ.arch == arch) & (summ.condition != "ae_only")]
            g = g.assign(bpp=g.condition.str[2:].astype(int) / 64).sort_values("bpp")
            ax.errorbar(g.bpp, g.rel_err_mean, yerr=g.rel_err_std, fmt="-o", ms=4, capsize=2, label=SET_LABEL[s])
        ax.set_title(f"VP-CAE ({name})")
        ax.set_xlabel("Bit rate [bpp]")
        ax.set_ylabel("relative error of z approximation")
        ax.set_xticks([d / 64 for d in DTS])
        ax.set_ylim(0, 1)
        ax.grid(color="#dddddd", lw=0.6)
    axes[1].legend(fontsize=9)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"ood_relerr.{ext}", dpi=170)
    plt.close(fig)


def psnr(a, b):
    """PSNR [dB]．"""
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float(10 * np.log10(255.0 ** 2 / max(mse, 1e-10)))


def pick_image(s):
    """seed 0 の Theis 構造の AE 単体の PSNR が中央値の画像を選ぶ．"""
    df = pd.read_csv(OUT / s / "theis" / "0" / "per_image.csv")
    d = df[df.condition == "ae_only"].sort_values("psnr").reset_index(drop=True)
    return d.loc[len(d) // 2, "image"]


def fig_examples(summ):
    """セットごとの復元画像の例（中央 128×128 の拡大）．"""
    sets = present_sets(summ)
    fig, axes = plt.subplots(len(sets), len(EX_COLS), figsize=(2.4 * len(EX_COLS), 2.75 * len(sets)), squeeze=False)
    for i, s in enumerate(sets):
        name = pick_image(s)
        orig = dict(load_set(s))[name]
        h, w = orig.shape[:2]
        t, l = (h - CROP) // 2, (w - CROP) // 2
        for j, (arch, cond, title) in enumerate(EX_COLS):
            ax = axes[i][j]
            img = orig if arch == "orig" else np.asarray(Image.open(OUT / s / arch / "0" / "recon" / cond / f"{name}.png"))
            ax.imshow(img[t:t + CROP, l:l + CROP], interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(title, fontsize=9)
            if j == 0:
                ax.set_ylabel(f"{SET_LABEL[s]}\n{name}", fontsize=8)
            else:
                ax.set_xlabel(f"{psnr(orig, img):.2f} dB (whole image)", fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"ood_examples.{ext}", dpi=170)
    plt.close(fig)


def table(summ):
    """表を作る（Kodak24 との差を含む）．"""
    base = summ[summ.set == "kodak"].set_index(["arch", "condition"])
    t = summ.copy()
    for m in ("psnr", "ssim", "msssim"):
        t[f"{m}_minus_kodak"] = t.apply(lambda r: r[f"{m}_mean"] - base.loc[(r.arch, r.condition), f"{m}_mean"], axis=1)
    t.to_csv(FIG / "ood_table.csv", index=False)
    return t


def main():
    """図と表を作る．"""
    FIG.mkdir(parents=True, exist_ok=True)
    summ = pd.read_csv(OUT / "summary.csv")
    fig_rd(summ)
    fig_relerr(summ)
    fig_examples(summ)
    t = table(summ)
    print(t.pivot_table(index=["arch", "condition"], columns="set", values="psnr_minus_kodak").round(2).to_string())


if __name__ == "__main__":
    main()
