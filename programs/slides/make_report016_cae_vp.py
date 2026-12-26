"""order_025：report_016 の Figure 4 形式の図を，CAE（論文の値）と VP-CAE（Theis 構造）の 2 本の折れ線にする．

入力（読み込むだけ）:
    outputs/ex003_kodak_vpcae_theis/figures/tables/vpcae_curves.csv : VP-CAE（Theis 構造，3 seed の平均と標準偏差．
                                                                     report_016 の値．V は μ を含む）
    theis-cae の outputs/ex001_kodak_cae/figures/curves.csv          : CAE (ensemble) [paper]（論文の Figure 4 の値）
保存先: outputs/ex003_kodak_vpcae_theis/figures/slides/
    fig_rd_cae_vpcae      : PSNR，SSIM，MS-SSIM の 3 枚を横に並べた図（元の figure4_vpcae_paper_wide と同じ形式）
    fig_rd_cae_vpcae_{psnr,ssim,msssim} : 指標ごとの正方形の図
縦軸の範囲は元の図（wide 版）と同じ規則で，VP-CAE の平均 − 標準偏差が収まるように下端を決める．

実行例:
    .venv_pytorch/bin/python programs/slides/make_report016_cae_vp.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EX003_FIG = ROOT / "outputs" / "ex003_kodak_vpcae_theis" / "figures"
OUT = EX003_FIG / "slides"
CURVES = Path("/home/user/workspace/theis-cae/outputs/ex001_kodak_cae/figures/curves.csv")  # 読み取りのみ
METRICS = [("psnr", "PSNR [dB]", (20, 45)), ("ssim", "SSIM", (0.65, 1.0)), ("msssim", "MS-SSIM", (0.75, 1.0))]
CAE = ("CAE (ensemble) [paper]", "CAE (ensemble)", "#000000")
VP = ("theis", "VP-CAE", "#009E73")


def draw(ax, vp, base, metric, ylabel, ylim):
    """1 つの指標のレート歪み曲線（CAE と VP-CAE）を描く．

    Args:
        ax (matplotlib.axes.Axes): 描画先．
        vp (pd.DataFrame): vpcae_curves.csv（Theis 構造の行）．
        base (pd.DataFrame): curves.csv．
        metric (str): "psnr"，"ssim"，"msssim"．
        ylabel (str): 縦軸のラベル．
        ylim (tuple[float, float]): 元の図の縦軸の範囲．
    Returns:
        None
    """
    c = base[(base.curve == CAE[0]) & (base.metric == metric)].sort_values("bpp")
    ax.plot(c["bpp"], c["value"], "-", color=CAE[2], lw=1.8, label=CAE[1])
    mean, std = vp[f"{metric}_mean"], vp[f"{metric}_std"].fillna(0)
    ax.plot(vp["bpp"], mean, "-o", color=VP[2], lw=2.2, ms=4.5, label=VP[1])
    ax.fill_between(vp["bpp"], mean - std, mean + std, color=VP[2], alpha=0.25, lw=0)
    lo = min(ylim[0], float((mean - std).min()))
    ax.set_xlim(0, 3)
    ax.set_ylim(np.floor(lo) if metric == "psnr" else np.floor(lo * 20) / 20, ylim[1])
    ax.set_xlabel("Bit rate [bpp]")
    ax.set_ylabel(ylabel)
    ax.grid(color="#dddddd", lw=0.6)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)


def save(fig, stem):
    """PNG と PDF で保存する．

    Args:
        fig (matplotlib.figure.Figure): 図．
        stem (str): ファイル名（拡張子なし）．
    Returns:
        None
    """
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=200)
    plt.close(fig)


def main():
    """3 枚を並べた図と，指標ごとの図を作る．"""
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.size"] = 12
    vp = pd.read_csv(EX003_FIG / "tables" / "vpcae_curves.csv")
    vp = vp[vp.arch == VP[0]].sort_values("bpp")
    base = pd.read_csv(CURVES)
    fig, axes = plt.subplots(1, 3, figsize=(19.2, 6.4))
    for ax, (m, label, ylim) in zip(axes, METRICS):
        draw(ax, vp, base, m, label, ylim)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, "fig_rd_cae_vpcae")
    for m, label, ylim in METRICS:
        fig, ax = plt.subplots(figsize=(6.4, 6.4))
        draw(ax, vp, base, m, label, ylim)
        ax.legend(loc="lower right", fontsize=12)
        fig.tight_layout()
        save(fig, f"fig_rd_cae_vpcae_{m}")


if __name__ == "__main__":
    main()
