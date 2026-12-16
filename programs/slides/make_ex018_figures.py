"""order_018（report_018）のゼミ発表スライド用の図，切り出し画像，数値を作る．

保存先: outputs/ex0031_kodak_vpcae_theis_large_dt/figures/slides/
    fig_rel_err   : D̃ と学習特徴量の相対誤差（両対数）
    fig_psnr      : D̃ と Kodak24 の PSNR（AE 単体を水平線で示す）
    fig_rd        : ビットレートと PSNR（VP-CAE と CAE，JPEG，JPEG 2000．横軸は対数）
    fig_noise     : Kodak24 の相対誤差と PSNR（VP-CAE と，同じ大きさのガウスノイズ）
    fig_multi_init: BCD の初期値 1 通りと 5 通りの最良の PSNR（検証パッチ）
    crop_{画像}_{列}.png : ex003 の Figure 5 と同じ拡大位置の 128×128 の切り出し（3 倍に拡大，最近傍）
    numbers.json  : スライドに載せる数値
図の文字は BIZ UDGothic とする．値は全て seed 0 である．

実行例:
    .venv_pytorch/bin/python programs/slides/make_ex018_figures.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EX003 = ROOT / "outputs" / "ex003_kodak_vpcae_theis"
EX31 = ROOT / "outputs" / "ex0031_kodak_vpcae_theis_large_dt"
FIG = EX31 / "figures" / "slides"
CURVES = Path("/home/user/workspace/theis-cae/outputs/ex001_kodak_cae/figures/curves.csv")  # 読み取りのみ
KODAK = ROOT / "datasets" / "raw" / "kodak"
FONT = ROOT / ".ai" / "pptx-render" / "programs" / "pptx_renderer" / "fonts" / "vendor" / "BIZUDGothic-Regular.ttf"
EX003_DTS = [16, 24, 32, 48, 64, 96, 128, 160, 192]
LARGE_DTS = [384, 768, 1536, 3072]
CROP_COLS = [("orig", None), ("dt192", 192), ("dt768", 768), ("dt3072", 3072), ("ae", "ae")]
BASE = [("CAE (ensemble) [ours]", "CAE", "#000000"), ("JPEG 2000 [ours]", "JPEG 2000", "#e6b300"),
        ("JPEG (4:2:0, optimized) [ours]", "JPEG", "#ff0000")]
C_LARGE, C_NOISE, C_AE = "#D55E00", "#009E73", "#444444"
CROP, SCALE = 128, 3
DT = r"$\tilde{D}$"
BPP_TICKS = [0.25, 0.5, 1, 2, 4, 8, 16, 32]


def setup_font():
    """日本語のフォントを設定する．"""
    font_manager.fontManager.addfont(str(FONT))
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(FONT)).get_name()
    plt.rcParams["font.size"] = 17
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["mathtext.fontset"] = "cm"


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


def summary_dir(dt):
    """D̃ の結果のディレクトリ（seed 0）を返す．

    Args:
        dt (int): D̃．
    Returns:
        Path: summary.json と kodak/ を含むディレクトリ．
    """
    root = EX31 if dt in LARGE_DTS else EX003
    return root / "vpcae_theis" / f"Dt{dt}" / "0"


def load_table():
    """D̃ ごとの相対誤差と画質の表を作る．

    Returns:
        pd.DataFrame: 列 dt，bpp，large，rel_err，psnr，ssim，msssim．
    """
    rows = []
    for dt in EX003_DTS + LARGE_DTS:
        s = json.load(open(summary_dir(dt) / "summary.json"))
        k = s["kodak"]
        rows.append({"dt": dt, "bpp": dt / 64, "large": dt in LARGE_DTS, "rel_err": s["train_rel_err"],
                     "psnr": k["psnr_mean"], "ssim": k["ssim_mean"], "msssim": k["msssim_mean"]})
    return pd.DataFrame(rows)


def ae_only():
    """AE 単体（seed 0）の Kodak24 の平均．

    Returns:
        dict[str, float]: psnr，ssim，msssim．
    """
    df = pd.read_csv(EX003 / "ae_theis" / "lr0.0001_bs32" / "0" / "kodak_ae_only" / "per_image.csv")
    return df[["psnr", "ssim", "msssim"]].mean().to_dict()


def scatter_dt(ax, t, col):
    """ex003 と本実験の点を区別せず，1 本の VP-CAE の曲線として描く．

    Args:
        ax (matplotlib.axes.Axes): 軸．
        t (pd.DataFrame): load_table の表．
        col (str): 縦軸の列．
    """
    d = t.sort_values("dt")
    ax.plot(d.dt, d[col], "-o", color=C_LARGE, lw=2.2, ms=7, label="VP-CAE")
    ax.set_xscale("log", base=2)
    ax.set_xlabel(f"パターン数 {DT}")
    ax.grid(color="#dddddd", lw=0.6)
    top = ax.secondary_xaxis("top", functions=(lambda d: d / 64, lambda b: b * 64))
    top.set_xticks(BPP_TICKS, [f"{b:g}" for b in BPP_TICKS])
    top.set_xlabel("ビットレート [bpp]")


def fig_rel_err(t):
    """D̃ と相対誤差．"""
    fig, ax = plt.subplots(figsize=(6.4, 6.4))
    scatter_dt(ax, t, "rel_err")
    ax.set_yscale("log")
    ax.set_ylabel("相対誤差 (学習特徴量)")
    ax.legend(loc="lower left")
    save(fig, "fig_rel_err")


def fig_psnr(t, ae):
    """D̃ と PSNR．"""
    fig, ax = plt.subplots(figsize=(6.4, 6.4))
    scatter_dt(ax, t, "psnr")
    ax.axhline(ae["psnr"], color=C_AE, ls="--", lw=1.5, label=f"AE単体 ({ae['psnr']:.2f} dB)")
    ax.set_ylabel("PSNR [dB] (Kodak24)")
    ax.legend(loc="lower right")
    save(fig, "fig_psnr")


METRICS = [("psnr", "PSNR [dB]", "{:.2f} dB"), ("ssim", "SSIM", "{:.3f}"), ("msssim", "MS-SSIM", "{:.4f}")]


def draw_metric(ax, t, ae, col, ylabel, fmt):
    """D̃ と画質の指標 1 つを軸に描く（AE 単体の値を破線で添える）．

    Args:
        ax (matplotlib.axes.Axes): 軸．
        t (pd.DataFrame): load_table の表．
        ae (dict[str, float]): AE 単体の psnr，ssim，msssim．
        col (str): 指標の列名（psnr，ssim，msssim）．
        ylabel (str): 縦軸の名前（"(Kodak24)" を付けて表示する）．
        fmt (str): 凡例の AE 単体の値の書式．
    """
    scatter_dt(ax, t, col)
    ax.axhline(ae[col], color=C_AE, ls="--", lw=1.5, label=f"AE単体 ({fmt.format(ae[col])})")
    ax.set_ylabel(f"{ylabel} (Kodak24)")
    ax.legend(loc="lower right")


def fig_ssim_msssim(t, ae):
    """D̃ と SSIM，D̃ と MS-SSIM の図を 1 枚ずつ作る（fig_psnr と同じ形式）．

    Args:
        t (pd.DataFrame): load_table の表．
        ae (dict[str, float]): AE 単体の指標．
    """
    for col, ylabel, fmt in METRICS[1:]:
        fig, ax = plt.subplots(figsize=(6.4, 6.4))
        draw_metric(ax, t, ae, col, ylabel, fmt)
        save(fig, f"fig_{col}")


def fig_quality3(t, ae):
    """PSNR，SSIM，MS-SSIM を横に 3 つ並べた図．

    Args:
        t (pd.DataFrame): load_table の表．
        ae (dict[str, float]): AE 単体の指標．
    """
    fig, axes = plt.subplots(1, 3, figsize=(19.2, 6.4))
    for ax, (col, ylabel, fmt) in zip(axes, METRICS):
        draw_metric(ax, t, ae, col, ylabel, fmt)
    save(fig, "fig_quality3")


def fig_rd(t, ae):
    """ビットレートと PSNR（比較手法を含む）．"""
    base = pd.read_csv(CURVES)
    fig, ax = plt.subplots(figsize=(9, 5.6))
    for curve, label, color in BASE:
        c = base[(base.curve == curve) & (base.metric == "psnr")].sort_values("bpp")
        ax.plot(c.bpp, c.value, color=color, lw=2.2, label=label)
    ax.plot(t.bpp, t.psnr, "-o", color=C_LARGE, lw=2.2, ms=6, label="VP-CAE (Theis構造)")
    ax.axhline(ae["psnr"], color=C_AE, ls="--", lw=1.5, label="AE単体")
    for b_cae, dt in ((1.0, 384), (2.0, 768)):
        y = t.loc[t.dt == dt, "psnr"].item()
        ax.annotate("", xy=(b_cae, y), xytext=(dt / 64, y), arrowprops=dict(arrowstyle="<->", color="#555555", lw=1.5))
        ax.text(np.sqrt(b_cae * dt / 64), y + 0.6, "約6倍", ha="center", fontsize=15, color="#555555")
    ax.set_xscale("log", base=2)
    ax.set_xticks(BPP_TICKS, [f"{b:g}" for b in BPP_TICKS])
    ax.set_xlim(0.2, 60)
    ax.set_xlabel("ビットレート [bpp] (対数)")
    ax.set_ylabel("PSNR [dB] (Kodak24)")
    ax.grid(color="#dddddd", lw=0.6)
    ax.legend(loc="lower right", fontsize=14)
    save(fig, "fig_rd")


def fig_noise(noise, ae):
    """相対誤差と PSNR（VP-CAE とガウスノイズ）．"""
    fig, ax = plt.subplots(figsize=(7, 5.6))
    ax.plot(noise.rel_err, noise.vp_psnr, "-o", color=C_LARGE, lw=2.2, ms=7, label="VP-CAE ($\\mathbf{Va}+\\boldsymbol{\\mu}$)")
    ax.plot(noise.rel_err, noise.noise_psnr, "--s", color=C_NOISE, lw=2.2, ms=6, label="同じ大きさのガウスノイズ")
    for _, r in noise.iterrows():
        ax.annotate(f"{int(r['dt'])}", (r["rel_err"], r["vp_psnr"]), fontsize=12, xytext=(6, -14), textcoords="offset points")
    ax.axhline(ae["psnr"], color=C_AE, ls="--", lw=1.5, label="AE単体")
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_xlabel("Kodak24の相対誤差 (対数，右ほど小さい)")
    ax.set_ylabel("PSNR [dB] (Kodak24)")
    ax.grid(color="#dddddd", lw=0.6)
    ax.legend(loc="lower right", fontsize=14)
    save(fig, "fig_noise")


def fig_multi_init(mi):
    """BCD の初期値の比較（検証パッチの PSNR）．"""
    fig, ax = plt.subplots(figsize=(7, 5.2))
    x = np.arange(len(mi))
    ax.bar(x - 0.2, mi.psnr_base, 0.4, color="#999999", label="初期値1通り (通常)")
    ax.bar(x + 0.2, mi.psnr_best, 0.4, color=C_LARGE, label="5通りの最良")
    for i, r in mi.iterrows():
        ax.text(i + 0.2, r["psnr_best"] + 0.4, f"+{r['psnr_gain']:.2f}", ha="center", fontsize=14)
    ax.set_xticks(x, [f"{DT}={d}" for d in mi.dt])
    ax.set_ylim(25, 50)
    ax.set_ylabel("PSNR [dB] (検証パッチ)")
    ax.grid(color="#dddddd", lw=0.6, axis="y")
    ax.legend(loc="upper left", fontsize=14)
    save(fig, "fig_multi_init")


def crops():
    """ex003 の Figure 5 と同じ画像と拡大位置で切り出し，PSNR を返す．

    Returns:
        list[dict]: 画像ごとの名前と各列の PSNR．
    """
    selection = json.load(open(EX003 / "figures" / "figure5_selection.json"))
    ae_dir = EX003 / "ae_theis" / "lr0.0001_bs32" / "0" / "kodak_ae_only"
    psnr = {key: pd.read_csv((ae_dir if key == "ae" else summary_dir(key) / "kodak") / "per_image.csv")
            .set_index("image")["psnr"].to_dict() for _, key in CROP_COLS[1:]}
    out = []
    for sel in selection:
        name, (top, left) = sel["image"], sel["crop_top_left"]
        row = {"image": name, "reason": sel["reason"]}
        for col, key in CROP_COLS:
            if key is None:
                path = KODAK / f"{name}.png"
            elif key == "ae":
                path = ae_dir / "recon" / f"{name}.png"
            else:
                path = summary_dir(key) / "kodak" / "recon" / f"{name}.png"
            img = Image.open(path).convert("RGB").crop((left, top, left + CROP, top + CROP))
            img.resize((CROP * SCALE, CROP * SCALE), Image.NEAREST).save(FIG / f"crop_{name}_{col}.png")
            if key is not None:
                row[col] = psnr[key][name]
        out.append(row)
    return out


def main():
    """全ての図と数値を作る．"""
    FIG.mkdir(parents=True, exist_ok=True)
    setup_font()
    t, ae = load_table(), ae_only()
    noise = pd.read_csv(EX31 / "diagnosis" / "noise_summary.csv")
    mi = pd.read_csv(EX31 / "diagnosis" / "multi_init.csv")
    fig_rel_err(t)
    fig_psnr(t, ae)
    fig_ssim_msssim(t, ae)
    fig_quality3(t, ae)
    fig_rd(t, ae)
    fig_noise(noise, ae)
    fig_multi_init(mi)
    m = pd.read_csv(EX003 / "figures" / "tables" / "metrics_at_bpp.csv")
    ref = {f"{meth}@{b}": m[(m.method == f"{meth} [ours]") & (m.bpp == b)].psnr.item()
           for meth in ("CAE (ensemble)", "JPEG (4:2:0, optimized)") for b in (1.0, 2.0)}
    summaries = {dt: json.load(open(summary_dir(dt) / "summary.json")) for dt in LARGE_DTS}
    numbers = {"table": t.to_dict(orient="records"), "ae_only": ae, "ref_psnr": ref,
               "noise": noise.to_dict(orient="records"), "multi_init": mi.to_dict(orient="records"),
               "crops": crops(),
               "runs": {dt: {k: s[k] for k in ("iterations", "stop_reason", "last_rel_decrease", "time_sec", "vram_learn_gib",
                                               "valid_patch_rel_err", "valid_patch_psnr")}
                        | {"bcd_sec": s["kodak"]["time_bcd"]} for dt, s in summaries.items()}}
    json.dump(numbers, open(FIG / "numbers.json", "w"), indent=2, ensure_ascii=False)
    print(f"[figures] {FIG}")


if __name__ == "__main__":
    main()
