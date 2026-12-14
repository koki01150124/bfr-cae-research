"""order_018 Step 4：D̃ を大きく増やした VP-CAE の図と表を作る．

ex003（D̃ ≤ 192）と本実験（D̃ = 384〜3072）の seed 0 の結果を合わせて，
近似誤差と画質の関係，補助の診断，復元画像の比較を図にする．

使い方（プロジェクトのルートから，large_dt.py run と diagnosis.py の終了後）:
    .venv_pytorch/bin/python programs/ex0031_kodak_vpcae_theis_large_dt/plots.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EX003_OUT = PROJECT_ROOT / "outputs" / "ex003_kodak_vpcae_theis"
OUT = PROJECT_ROOT / "outputs" / "ex0031_kodak_vpcae_theis_large_dt"
FIG = OUT / "figures"
KODAK_DIR = PROJECT_ROOT / "datasets" / "raw" / "kodak"
EX003_DTS = [16, 24, 32, 48, 64, 96, 128, 160, 192]
LARGE_DTS = [384, 768, 1536, 3072]
RECON_DTS = [192, 768, 3072]
SEED = 0
CROP = 128
COLOR_EX003, COLOR_LARGE, COLOR_AE = "#1f77b4", "#d62728", "#444444"


def summary_path(dt):
    """D̃ の summary.json のパスを返す．

    Args:
        dt (int): D̃．
    Returns:
        Path: summary.json のパス．
    """
    root = OUT if dt in LARGE_DTS else EX003_OUT
    return root / "vpcae_theis" / f"Dt{dt}" / str(SEED) / "summary.json"


def load_table():
    """全ての D̃ の結果を 1 つの表にする（存在する条件のみ）．

    Returns:
        pd.DataFrame: D̃ ごとの相対誤差，画質，反復回数，時間．
    """
    rows = []
    for dt in EX003_DTS + LARGE_DTS:
        path = summary_path(dt)
        if not path.exists():
            continue
        s = json.load(open(path))
        k = s["kodak"]
        rows.append({"dt": dt, "bpp": dt / 64, "source": "ex0031" if dt in LARGE_DTS else "ex003",
                     "train_rel_err": s["train_rel_err"], "valid_patch_rel_err": s.get("valid_patch_rel_err", np.nan),
                     "kodak_rel_err": k.get("rel_err_mean", np.nan), "kodak_psnr": k["psnr_mean"],
                     "kodak_ssim": k["ssim_mean"], "kodak_msssim": k["msssim_mean"],
                     "valid_patch_psnr": s["valid_patch_psnr"], "used_patterns": s["used_patterns"],
                     "iterations": s["iterations"], "stop_reason": s["stop_reason"],
                     "last_rel_decrease": s.get("last_rel_decrease", np.nan), "learn_time_sec": s["time_sec"],
                     "bcd_time_kodak_median_sec": k["time_bcd"], "bcd_sweeps_kodak_median": k["sweeps"]})
    return pd.DataFrame(rows)


def ae_only():
    """AE 単体（量子化なし，seed 0）の Kodak24 の平均を返す．

    Returns:
        dict[str, float]: psnr，ssim，msssim．
    """
    df = pd.read_csv(EX003_OUT / "ae_theis" / "lr0.0001_bs32" / str(SEED) / "kodak_ae_only" / "per_image.csv")
    return df[["psnr", "ssim", "msssim"]].mean().to_dict()


def add_bpp_axis(ax):
    """横軸 D̃（対数）の上側に bpp の目盛を加える．

    Args:
        ax (matplotlib.axes.Axes): 対象の軸．
    Returns:
        None
    """
    top = ax.secondary_xaxis("top", functions=(lambda d: d / 64, lambda b: b * 64))
    top.set_xlabel("Bit rate [bpp]")


def plot_by_source(ax, df, col):
    """ex003 と本実験の点を色分けして，D̃ に対する値を描く．

    Args:
        ax (matplotlib.axes.Axes): 対象の軸．
        df (pd.DataFrame): load_table の表．
        col (str): 縦軸の列名．
    Returns:
        None
    """
    ax.plot(df.dt, df[col], color="#999999", lw=1, zorder=1)
    for src, color, label in (("ex003", COLOR_EX003, "ex003 (D̃ ≤ 192)"), ("ex0031", COLOR_LARGE, "this work (D̃ ≥ 384)")):
        d = df[df.source == src]
        ax.scatter(d.dt, d[col], color=color, s=25, zorder=2, label=label)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Number of patterns D̃")
    ax.grid(alpha=0.3)


def save(fig, name):
    """図を PNG と PDF で保存する．

    Args:
        fig (matplotlib.figure.Figure): 図．
        name (str): ファイル名（拡張子なし）．
    Returns:
        None
    """
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_rel_err(df):
    """D̃ と近似の相対誤差の図（学習特徴量，検証パッチ）．"""
    fig, ax = plt.subplots(figsize=(5, 5))
    plot_by_source(ax, df, "train_rel_err")
    d = df.dropna(subset=["valid_patch_rel_err"])
    ax.scatter(d.dt, d.valid_patch_rel_err, marker="x", color="k", s=30, label="validation patches", zorder=3)
    ax.set_yscale("log")
    ax.set_ylabel("Relative error ‖z − (Va + μ)‖² / ‖z − μ‖²")
    add_bpp_axis(ax)
    ax.legend()
    save(fig, "fig_rel_err_vs_dt")


def fig_quality(df, ae):
    """D̃ と Kodak24 の PSNR，SSIM，MS-SSIM の図（AE 単体を水平線で示す）．"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, (col, key, label) in zip(axes, (("kodak_psnr", "psnr", "PSNR [dB]"), ("kodak_ssim", "ssim", "SSIM"),
                                            ("kodak_msssim", "msssim", "MS-SSIM"))):
        plot_by_source(ax, df, col)
        ax.axhline(ae[key], color=COLOR_AE, ls="--", label=f"AE only ({ae[key]:.4g})")
        ax.set_ylabel(label)
        add_bpp_axis(ax)
        ax.legend(loc="lower right")
    save(fig, "fig_quality_vs_dt")


def fig_psnr_vs_rel_err(ae, noise):
    """Kodak24 の特徴量の相対誤差（画像ごとの値の平均）と PSNR の図（VP-CAE と，同じ大きさのガウスノイズ）．

    Args:
        ae (dict[str, float]): AE 単体の指標．
        noise (pd.DataFrame): diagnosis/noise_summary.csv（dt，rel_err，vp_psnr，noise_psnr など）．
    Returns:
        None
    """
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(noise.rel_err, noise.vp_psnr, "o-", color=COLOR_LARGE, ms=5, label="VP-CAE (Va + μ)")
    ax.plot(noise.rel_err, noise.noise_psnr, "s--", color="#2ca02c", ms=4, label="Gaussian noise (same rel. err.)")
    for _, r in noise.iterrows():
        ax.annotate(f"D̃={int(r['dt'])}", (r["rel_err"], r["vp_psnr"]), fontsize=7, xytext=(4, -10),
                    textcoords="offset points")
    ax.axhline(ae["psnr"], color=COLOR_AE, ls="--", label=f"AE only ({ae['psnr']:.2f} dB)")
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_xlabel("Relative error of z on Kodak24 (log, decreasing →)")
    ax.set_ylabel("Kodak24 PSNR [dB]")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    save(fig, "fig_psnr_vs_rel_err")


def fig_multi_init(mi):
    """BCD の初期値 1 通りと 5 通りの最良の比較（相対誤差と PSNR）．"""
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    x = np.arange(len(mi))
    for ax, (a, b, label) in zip(axes, (("rel_err_base", "rel_err_best", "Relative error (validation patches)"),
                                        ("psnr_base", "psnr_best", "PSNR [dB] (validation patches)"))):
        ax.bar(x - 0.2, mi[a], 0.4, label="1 initialization (default)")
        ax.bar(x + 0.2, mi[b], 0.4, label="best of 5 initializations")
        ax.set_xticks(x, [f"D̃={d}" for d in mi.dt])
        ax.set_ylabel(label)
        ax.legend()
        ax.grid(alpha=0.3, axis="y")
    save(fig, "fig_multi_init")


def recon_image(dt, name):
    """D̃（None なら AE 単体）の復元画像を読み込む．

    Args:
        dt (int | None): D̃．
        name (str): 画像名．
    Returns:
        np.ndarray: (H,W,3) uint8．
    """
    if dt is None:
        path = EX003_OUT / "ae_theis" / "lr0.0001_bs32" / str(SEED) / "kodak_ae_only" / "recon" / f"{name}.png"
    else:
        path = summary_path(dt).parent / "kodak" / "recon" / f"{name}.png"
    return np.asarray(Image.open(path).convert("RGB"))


def fig_recon(table):
    """ex003 の Figure 5 と同じ 3 枚の画像・拡大位置で，D̃ = 192，768，3072 と AE 単体を並べる．"""
    selection = json.load(open(EX003_OUT / "figures" / "figure5_selection.json"))
    psnr = {}
    for dt in RECON_DTS:
        df = pd.read_csv(summary_path(dt).parent / "kodak" / "per_image.csv").set_index("image")
        psnr[dt] = df["psnr"].to_dict()
    ae_df = pd.read_csv(EX003_OUT / "ae_theis" / "lr0.0001_bs32" / str(SEED) / "kodak_ae_only" / "per_image.csv")
    psnr[None] = ae_df.set_index("image")["psnr"].to_dict()
    cols = [("Original", "orig")] + [(f"VP-CAE D̃={d} ({d / 64:g} bpp)", d) for d in RECON_DTS] + [("AE only", None)]
    fig, axes = plt.subplots(len(selection), len(cols), figsize=(3 * len(cols), 3.3 * len(selection)))
    for i, sel in enumerate(selection):
        name, (top, left) = sel["image"], sel["crop_top_left"]
        orig = np.asarray(Image.open(KODAK_DIR / f"{name}.png").convert("RGB"))
        for j, (title, key) in enumerate(cols):
            img = orig if key == "orig" else recon_image(key, name)
            ax = axes[i, j]
            ax.imshow(img[top:top + CROP, left:left + CROP], interpolation="nearest")
            ax.set_xticks([]), ax.set_yticks([])
            sub = name if key == "orig" else f"{psnr[key][name]:.2f} dB"
            ax.set_title(f"{title}\n{sub}" if i == 0 else sub, fontsize=9)
    save(fig, "fig_recon_large_dt")


def main():
    """全ての図と表を作る．"""
    FIG.mkdir(parents=True, exist_ok=True)
    table = load_table()
    table.to_csv(FIG / "table_large_dt.csv", index=False)
    print(table.to_string(index=False))
    ae = ae_only()
    noise_path = OUT / "diagnosis" / "noise_summary.csv"
    noise = pd.read_csv(noise_path) if noise_path.exists() else None
    fig_rel_err(table)
    fig_quality(table, ae)
    if noise is not None:
        fig_psnr_vs_rel_err(ae, noise)
    mi_path = OUT / "diagnosis" / "multi_init.csv"
    if mi_path.exists():
        fig_multi_init(pd.read_csv(mi_path))
    if all(summary_path(d).exists() for d in RECON_DTS):
        fig_recon(table)


if __name__ == "__main__":
    main()
