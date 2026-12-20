"""order_021：BER スイープと 1 ビットの反転の実験の図と表．

出力（outputs/ex006_kodak_bsc_2bpp/figures/）:
    table_sweep.csv              : 手法 × BER の PSNR，SSIM，MS-SSIM，ΔPSNR，MSE(X̂, X̃)，誤りの検出率の平均と標準偏差
    table_single_flip.csv        : 手法ごとの 1 ビットの反転の影響の要約
    fig_ber_psnr / ssim / msssim : 横軸 BER（対数．左端は BER 0），縦軸 指標
    fig_ber_quality3             : 上の 3 つを横に並べたもの
    fig_ber_dpsnr                : ΔPSNR = PSNR(BER 0) − PSNR(BER)
    fig_ber_mse_shift            : MSE(X̂, X̃)（クリーンな復元からのずれ．対数）
    fig_ber_failure              : 可変長の手法の誤りの検出率と，復号できた割合
    fig_single_flip              : 1 ビットの反転による MSE(X̂, X̃) と，変化した画素の数の分布
    fig_vp_bits                  : 固定長の手法のビットごとの影響の大きさ（VP-CAE は ‖v_j‖² との関係も）
    fig_recon_{画像}              : 5 手法 × BER の復元画像
    fig_single_diff              : 1 ビットを反転したときのクリーンな復元との差（kodim04）
数値の集計: mask_seed（と学習 seed）ごとに 24 枚の平均を取り，その平均と標準偏差を示す．

実行例（プロジェクトのルートから）:
    .venv_pytorch/bin/python programs/ex006_kodak_bsc_2bpp/figures.py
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
from bitflip import EXAMPLE_BERS, EXAMPLE_IMAGES, OUTPUT_ROOT  # noqa: E402
from ext import PROJECT_ROOT  # noqa: E402
from single_flip import EXAMPLE_IMAGE, N_POSITIONS, SF_SEED  # noqa: E402

FIG = OUTPUT_ROOT / "figures"
KODAK = PROJECT_ROOT / "datasets" / "raw" / "kodak"
ORDER = ["vpcae", "cae", "binary_cae", "bfr_cae", "jpeg"]
STYLE = {  # 既定の配色を決まった順に使い，マーカーと線種でも区別する
    "vpcae": ("VP-CAE", "#257de0", "o", "-"),
    "cae": ("CAE (Theis, entropy coded)", "#f47230", "s", "--"),
    "binary_cae": ("Binary CAE", "#00b894", "^", "-."),
    "bfr_cae": ("BFR-CAE", "#f2a600", "D", ":"),
    "jpeg": ("JPEG", "#ee7fac", "v", (0, (5, 1, 1, 1))),
}
ZERO_X = 3e-6  # BER 0 を描く横軸の位置
TICKS = [ZERO_X, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
TICK_LABELS = ["0", "$10^{-5}$", "$10^{-4}$", "$10^{-3}$", "$10^{-2}$", "$10^{-1}$"]
METRICS = {"psnr": "PSNR [dB]", "ssim": "SSIM", "msssim": "MS-SSIM"}
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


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


def load_sweeps():
    """全ての手法の sweep.csv を読み込み，ΔPSNR を加える．

    Returns:
        pd.DataFrame: 画像 × BER × mask_seed（× 学習 seed）の行．
    """
    df = pd.concat([pd.read_csv(p) for p in sorted(OUTPUT_ROOT.glob("*/*/sweep.csv"))], ignore_index=True)
    clean = df[df.ber == 0].set_index(["method", "seed", "image"]).psnr.rename("psnr_clean")
    df = df.join(clean, on=["method", "seed", "image"])
    df["dpsnr"] = df.psnr_clean - df.psnr
    return df


def table_sweep(df):
    """手法 × BER の要約表（(学習 seed, mask_seed) ごとの 24 枚の平均の，平均と標準偏差）．

    Args:
        df (pd.DataFrame): load_sweeps の戻り値．
    Returns:
        pd.DataFrame: 要約表．
    """
    cols = ["psnr", "ssim", "msssim", "dpsnr", "mse_hat_tilde", "failed", "decoded_frac", "msssim_nan", "n_flipped"]
    per = df.groupby(["method", "ber", "seed", "mask_seed"])[cols].mean().reset_index()
    out = per.groupby(["method", "ber"])[cols].agg(["mean", "std"])
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    out["n_runs"] = per.groupby(["method", "ber"]).size()
    return out.reset_index()


def ber_axis(ax):
    """横軸を BER の対数軸にする（左端は BER 0）．

    Args:
        ax (matplotlib.axes.Axes): 軸．
    """
    ax.set_xscale("log")
    ax.set_xticks(TICKS, TICK_LABELS)
    ax.minorticks_off()
    ax.set_xlim(ZERO_X / 1.6, 0.16)
    ax.axvspan(ZERO_X * 1.6, 8e-6, color="#eeeeee", lw=0)  # BER 0 と対数軸の間の区切り
    ax.set_xlabel("Bit error rate (BER)")
    ax.grid(alpha=0.25, lw=0.6)


def draw_metric(ax, tab, col, ylabel, logy=False, methods=ORDER):
    """手法ごとに，BER に対する指標の曲線（平均 ± 標準偏差）を描く．

    Args:
        ax (matplotlib.axes.Axes): 軸．
        tab (pd.DataFrame): table_sweep の戻り値．
        col (str): 指標の列名（_mean，_std を除いた名前）．
        ylabel (str): 縦軸の名前．
        logy (bool): 縦軸を対数にするか．
        methods (list[str]): 描く手法．
    """
    for m in methods:
        t = tab[tab.method == m].sort_values("ber")
        if t.empty:
            continue
        label, color, marker, ls = STYLE[m]
        x = np.where(t.ber == 0, ZERO_X, t.ber)
        y, s = t[f"{col}_mean"].to_numpy(), t[f"{col}_std"].fillna(0).to_numpy()
        if logy:
            keep = (t.ber > 0).to_numpy()
            x, y, s = x[keep], y[keep], s[keep]
        line = x > ZERO_X  # BER 0 は線でつながず，点だけを描く
        ax.plot(x[line], y[line], color=color, marker=marker, ls=ls, lw=2, ms=7, mec="white", mew=1, label=label)
        ax.fill_between(x[line], (y - s)[line], (y + s)[line], color=color, alpha=0.15, lw=0)
        if (~line).any():
            ax.errorbar(x[~line], y[~line], yerr=s[~line], color=color, marker=marker, ms=7, mec="white", mew=1,
                        ls="none", capsize=3)
    ber_axis(ax)
    if logy:
        ax.set_yscale("log")
    ax.set_ylabel(ylabel)


def fig_metrics(tab):
    """BER に対する PSNR，SSIM，MS-SSIM，ΔPSNR，MSE(X̂, X̃) の図．

    Args:
        tab (pd.DataFrame): table_sweep の戻り値．
    """
    for col, ylabel in METRICS.items():
        fig, ax = plt.subplots(figsize=(6.4, 6.4))
        draw_metric(ax, tab, col, ylabel)
        ax.legend(frameon=False, fontsize=9)
        save(fig, f"fig_ber_{col}")
    fig, axes = plt.subplots(1, 3, figsize=(19.2, 6.4))
    for ax, (col, ylabel) in zip(axes, METRICS.items()):
        draw_metric(ax, tab, col, ylabel)
    axes[0].legend(frameon=False, fontsize=9)
    save(fig, "fig_ber_quality3")
    fig, ax = plt.subplots(figsize=(6.4, 6.4))
    draw_metric(ax, tab, "dpsnr", r"$\Delta$PSNR = PSNR(BER 0) $-$ PSNR(BER) [dB]")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "fig_ber_dpsnr")
    fig, ax = plt.subplots(figsize=(6.4, 6.4))
    draw_metric(ax, tab, "mse_hat_tilde", r"MSE($\hat X$, $\tilde X$) (pixel value$^2$)", logy=True)
    ax.legend(frameon=False, fontsize=9)
    save(fig, "fig_ber_mse_shift")


def fig_failure(tab):
    """可変長の手法の誤りの検出率と，復号できた割合．

    Args:
        tab (pd.DataFrame): table_sweep の戻り値．
    """
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 6.4))
    draw_metric(axes[0], tab, "failed", "Fraction of images with a detected decoding error", methods=["cae", "jpeg"])
    draw_metric(axes[1], tab, "decoded_frac", "Fraction of symbols decoded before the error (CAE)", methods=["cae"])
    axes[0].legend(frameon=False, fontsize=9)
    save(fig, "fig_ber_failure")


def load_single():
    """全ての手法の single_flip.csv を読み込む．

    Returns:
        pd.DataFrame: 結果（無ければ空）．
    """
    paths = sorted(OUTPUT_ROOT.glob("*/0/single_flip.csv"))
    return pd.concat([pd.read_csv(p) for p in paths], ignore_index=True) if paths else pd.DataFrame()


def table_single(sf):
    """1 ビットの反転の影響の要約．

    Args:
        sf (pd.DataFrame): load_single の戻り値．
    Returns:
        pd.DataFrame: 手法ごとの要約．
    """
    g = sf.groupby("method")
    out = pd.DataFrame({
        "n": g.size(),
        "delta_psnr_mean": g.delta_psnr.mean(), "delta_psnr_median": g.delta_psnr.median(),
        "delta_psnr_max": g.delta_psnr.max(),
        "mse_hat_tilde_mean": g.mse_hat_tilde.mean(), "mse_hat_tilde_median": g.mse_hat_tilde.median(),
        "changed_px_median": g.changed_px.median(), "changed_px_max": g.changed_px.max(),
        "changed_frac_median": g.changed_px.median() / (768 * 512),
        "max_abs_diff_median": g.max_abs_diff.median(),
    })
    if "failed" in sf:
        out["failed_rate"] = g.failed.mean()
    if "border_max" in sf:
        out["border_max_max"] = g.border_max.max()
    return out.reindex([m for m in ORDER if m in out.index]).reset_index()


def fig_single(sf):
    """1 ビットの反転による MSE(X̂, X̃) と，変化した画素の数の分布（箱ひげ図．対数）．

    Args:
        sf (pd.DataFrame): load_single の戻り値．
    """
    methods = [m for m in ORDER if m in set(sf.method)]
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 6.4))
    for ax, col, ylabel in [(axes[0], "mse_hat_tilde", r"MSE($\hat X$, $\tilde X$) of one bit flip"),
                            (axes[1], "changed_px", "Number of changed pixels")]:
        data = [np.maximum(sf[sf.method == m][col].to_numpy(), 1e-6 if col == "mse_hat_tilde" else 0.5)
                for m in methods]
        bp = ax.boxplot(data, whis=(1, 99), showfliers=False, patch_artist=True, widths=0.6)
        for patch, m in zip(bp["boxes"], methods):
            patch.set(facecolor=STYLE[m][1], alpha=0.5, edgecolor="#333333")
        for med in bp["medians"]:
            med.set(color="#333333", lw=2)
        ax.set_xticks(range(1, len(methods) + 1), [STYLE[m][0].replace(" (", "\n(") for m in methods], fontsize=9)
        ax.set_yscale("log")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25, lw=0.6)
    axes[1].axhline(768 * 512, color="#999999", ls=":", lw=1)
    axes[1].text(0.6, 768 * 512 * 1.15, "whole image", fontsize=9, color="#666666")
    fig.suptitle("Whiskers: 1st-99th percentile", fontsize=9, x=0.99, ha="right")
    save(fig, "fig_single_flip")


def fig_vp_bits(sf):
    """固定長の手法のビットごとの影響（画像と位置で平均）と，VP-CAE の ‖v_j‖² との関係．

    Args:
        sf (pd.DataFrame): load_single の戻り値．
    """
    fixed = [m for m in ["vpcae", "binary_cae", "bfr_cae"] if m in set(sf.method)]
    if not fixed:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 6.4))
    for m in fixed:
        per_bit = sf[sf.method == m].groupby("bit").mse_hat_tilde.mean().sort_values(ascending=False)
        label, color, marker, ls = STYLE[m]
        axes[0].plot(np.arange(len(per_bit)), per_bit.to_numpy(), color=color, ls=ls, lw=2, label=label)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Bit index (sorted by impact)")
    axes[0].set_ylabel(r"Mean MSE($\hat X$, $\tilde X$) of one bit flip")
    axes[0].legend(frameon=False, fontsize=9)
    axes[0].grid(alpha=0.25, lw=0.6)
    if "vpcae" in fixed:
        vp = sf[sf.method == "vpcae"].groupby("bit").agg(v=("vnorm2", "first"), e=("mse_hat_tilde", "mean"))
        axes[1].scatter(vp.v, vp.e, s=36, color=STYLE["vpcae"][1], edgecolor="white", lw=0.8)
        r = np.corrcoef(np.log(vp.v), np.log(vp.e))[0, 1]
        axes[1].set_xscale("log")
        axes[1].set_yscale("log")
        axes[1].set_xlabel(r"$\|\mathbf{v}_j\|^2$ (VP-CAE)")
        axes[1].set_ylabel(r"Mean MSE($\hat X$, $\tilde X$) of flipping bit $j$")
        axes[1].set_title(f"VP-CAE: correlation (log-log) r = {r:.2f}", fontsize=10)
        axes[1].grid(alpha=0.25, lw=0.6)
    save(fig, "fig_vp_bits")


def fig_recon(image):
    """5 手法 × BER の復元画像（mask_seed 0．二値 CAE と BFR-CAE は学習 seed 0）．

    Args:
        image (str): 画像名．
    """
    methods = [m for m in ORDER if (OUTPUT_ROOT / m / "0" / "examples" / f"{image}_ber0.png").exists()]
    fig, axes = plt.subplots(len(methods), len(EXAMPLE_BERS), figsize=(3.2 * len(EXAMPLE_BERS), 2.3 * len(methods)))
    for i, m in enumerate(methods):
        for j, ber in enumerate(EXAMPLE_BERS):
            ax = axes[i, j]
            ax.imshow(Image.open(OUTPUT_ROOT / m / "0" / "examples" / f"{image}_ber{ber:g}.png"))
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title("BER 0" if ber == 0 else f"BER {ber:g}", fontsize=11)
            if j == 0:
                ax.set_ylabel(STYLE[m][0].replace(" (", "\n("), fontsize=10)
    save(fig, f"fig_recon_{image}")


def fig_single_diff():
    """kodim04 で 1 ビットを反転したときの，クリーンな復元との差 |X̃ − X̂|（×8 で表示）．"""
    panels = []
    for m in ORDER:
        d = OUTPUT_ROOT / m / "0"
        clean = d / "examples" / f"{EXAMPLE_IMAGE}_ber0.png"
        flips = sorted((d / "single_examples").glob(f"{EXAMPLE_IMAGE}_*.png")) if (d / "single_examples").exists() else []
        if clean.exists() and flips:
            pick = [f for f in flips if "worstbit" in f.name or "trial0" in f.name][:1] or flips[:1]
            panels.append((m, clean, pick[0]))
    if not panels:
        return
    fig, axes = plt.subplots(2, len(panels), figsize=(3.4 * len(panels), 5.2))
    for j, (m, clean, flip) in enumerate(panels):
        a = np.asarray(Image.open(clean)).astype(np.int16)
        b = np.asarray(Image.open(flip)).astype(np.int16)
        axes[0, j].imshow(b.astype(np.uint8))
        axes[1, j].imshow(np.clip(np.abs(a - b).max(axis=2) * 8, 0, 255), cmap="gray_r", vmin=0, vmax=255)
        axes[0, j].set_title(STYLE[m][0].replace(" (", "\n("), fontsize=10)
        changed = int((np.abs(a - b).max(axis=2) > 0).sum())
        axes[1, j].set_xlabel(f"{changed:,} pixels changed", fontsize=9)
        for ax in axes[:, j]:
            ax.set_xticks([])
            ax.set_yticks([])
    axes[0, 0].set_ylabel("After one bit flip", fontsize=10)
    axes[1, 0].set_ylabel(r"$|\tilde X - \hat X|$ ($\times 8$)", fontsize=10)
    save(fig, "fig_single_diff")


def main():
    """全ての図と表を作る．"""
    FIG.mkdir(parents=True, exist_ok=True)
    tab = table_sweep(load_sweeps())
    tab.to_csv(FIG / "table_sweep.csv", index=False)
    fig_metrics(tab)
    fig_failure(tab)
    for image in EXAMPLE_IMAGES:
        fig_recon(image)
    sf = load_single()
    if not sf.empty:
        table_single(sf).to_csv(FIG / "table_single_flip.csv", index=False)
        fig_single(sf)
        fig_vp_bits(sf)
        fig_single_diff()
    print("保存先:", FIG)


if __name__ == "__main__":
    main()
