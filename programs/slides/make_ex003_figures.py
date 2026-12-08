"""ex003（order_016）のゼミ発表スライド用の図と数値を作る．

図（日本語のラベル，BIZ UDGothic）は outputs/ex003_kodak_vpcae_theis/figures/slides/ に保存する．
    fig_rd_psnr     : Kodak24 の PSNR とビットレート（比較手法は再現実装の計測値，Toderici et al. は論文値）
    fig_rd_ssim     : SSIM，MS-SSIM とビットレート
    fig_rd_all      : PSNR，SSIM，MS-SSIM の 3 つのグラフを並べた図（結果のスライド）
    fig_curves      : AE の検証 PSNR の学習曲線（3 seed の平均 ± 標準偏差）
    fig_gap         : AE 単体と VP-CAE（1.0，2.0 bpp）の Kodak24 の PSNR
    crop_{画像}_{列}_{bpp}.png : 復元画像の 128×128 の切り出し（4 倍に拡大，最近傍）
数値は numbers.json に保存し，スライドの作成（build_ex003_slides.py）で読み込む．

実行例:
    .venv_pytorch/bin/python programs/slides/make_ex003_figures.py
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "programs" / "ex003_kodak_vpcae_theis"))
import common  # noqa: E402
import figures as ex3fig  # noqa: E402

EXP = common.OUTPUT_ROOT
OUT = EXP / "figures" / "slides"
FONT = ROOT / ".ai" / "pptx-render" / "programs" / "pptx_renderer" / "fonts" / "vendor" / "BIZUDGothic-Regular.ttf"
VP = {"3layer": ("VP-CAE(3層構造)", "#CC79A7"), "theis": ("VP-CAE(Theis構造)", "#009E73")}
BASE = [("JPEG (4:2:0, optimized) [ours]", "JPEG", "#ff0000", "-"),
        ("JPEG 2000 [ours]", "JPEG 2000", "#e6b300", "-"),
        ("Toderici et al. (2016b) [paper]", "Toderici et al.(論文値)", "#6699ff", "--"),
        ("CAE (ensemble) [ours]", "CAE(Theis et al.)", "#000000", "-")]
CROP_IMAGES = ["kodim16", "kodim23", "kodim13"]
CROP_BPPS = [0.25, 0.375, 0.5, 1.0, 2.0]
SCALE = 4


def setup_font():
    """日本語のフォントを設定する．"""
    font_manager.fontManager.addfont(str(FONT))
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(FONT)).get_name()
    plt.rcParams["font.size"] = 18
    plt.rcParams["axes.unicode_minus"] = False


def save(fig, stem):
    """PNG と PDF で保存する．

    Args:
        fig (matplotlib.figure.Figure): 図．
        stem (str): 保存名．
    """
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=200)
    plt.close(fig)


def style(ax):
    """軸の見た目を整える．"""
    ax.grid(color="#dddddd", lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def plot_rd(ax, vp, base, metric):
    """レート・歪み曲線を 1 つの軸に描く．

    Args:
        ax (matplotlib.axes.Axes): 軸．
        vp (pd.DataFrame): VP-CAE の曲線（ex3fig.vpcae_curves）．
        base (pd.DataFrame): 比較手法の曲線（ex3fig.base_curves）．
        metric (str): "psnr"，"ssim"，"msssim"．
    """
    for curve, label, color, ls in BASE:
        c = base[(base.curve == curve) & (base.metric == metric)].sort_values("bpp")
        ax.plot(c["bpp"], c["value"], ls, color=color, lw=2, label=label)
    for arch in ("theis", "3layer"):
        label, color = VP[arch]
        c = vp[vp.arch == arch].sort_values("bpp")
        m, s = c[f"{metric}_mean"], c[f"{metric}_std"]
        ax.plot(c["bpp"], m, "-o", color=color, lw=2.5, ms=6, label=label)
        ax.fill_between(c["bpp"], m - s, m + s, color=color, alpha=0.25, lw=0)
    ax.set_xlim(0, 3)
    ax.set_xlabel("ビットレート [bpp]")
    style(ax)


def fig_rd(vp, base):
    """PSNR の曲線と，SSIM / MS-SSIM の曲線を作る．"""
    fig, ax = plt.subplots(figsize=(11, 5.6))
    plot_rd(ax, vp, base, "psnr")
    ax.set_ylabel("PSNR [dB]")
    ax.set_ylim(18, 45)
    ax.legend(fontsize=14, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    save(fig, "fig_rd_psnr")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax, (m, label) in zip(axes, [("ssim", "SSIM"), ("msssim", "MS-SSIM")]):
        plot_rd(ax, vp, base, m)
        ax.set_ylabel(label)
    axes[1].legend(fontsize=12, loc="lower right")
    save(fig, "fig_rd_ssim")
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.6))
    for ax, (m, label) in zip(axes, [("psnr", "PSNR [dB]"), ("ssim", "SSIM"), ("msssim", "MS-SSIM")]):
        plot_rd(ax, vp, base, m)
        ax.set_ylabel(label, fontsize=17)
        ax.xaxis.label.set_size(16)
        ax.tick_params(labelsize=15)
    axes[0].set_ylim(18, 45)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, fontsize=14, frameon=False, handlelength=1.6,
               columnspacing=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    for ext in ("png", "pdf"):  # 凡例を上に置くため，save（tight_layout を引数なしで呼ぶ）は使わない
        fig.savefig(OUT / f"fig_rd_all.{ext}", dpi=200)
    plt.close(fig)


def fig_curves():
    """AE の検証 PSNR の学習曲線を作る．"""
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for arch, (label, color) in VP.items():
        logs = [json.load(open(EXP / f"ae_{arch}" / "lr0.0001_bs32" / str(s) / "log.json")) for s in (0, 1, 2)]
        step = np.array(logs[0]["step"][1:]) / 1e4
        v = np.array([l["val_psnr"][1:] for l in logs])
        ax.plot(step, v.mean(0), color=color, lw=2.5, label=label.replace("VP-CAE", "AE"))
        ax.fill_between(step, v.mean(0) - v.std(0, ddof=1), v.mean(0) + v.std(0, ddof=1), color=color, alpha=0.25, lw=0)
    ax.set_xlabel("更新回数 [万回]")
    ax.set_ylabel("検証 PSNR [dB]")
    ax.set_ylim(30, 52)
    ax.legend(fontsize=16, loc="lower right")
    style(ax)
    save(fig, "fig_curves")


def fig_gap(numbers):
    """AE 単体と VP-CAE の Kodak24 の PSNR の棒グラフを作る．"""
    fig, ax = plt.subplots(figsize=(9, 5.2))
    keys = [("ae_only", "AE単体\n(量子化なし)"), ("2.0", "VP-CAE\n2.0 bpp"), ("1.0", "VP-CAE\n1.0 bpp")]
    w = 0.38
    for i, arch in enumerate(("3layer", "theis")):
        label, color = VP[arch]
        vals = [numbers["gap"][arch][k] for k, _ in keys]
        bars = ax.bar(np.arange(3) + (i - 0.5) * w, vals, w, color=color, label=label[len("VP-CAE("):-1])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=15)
    ax.set_xticks(np.arange(3))
    ax.set_xticklabels([k[1] for k in keys], fontsize=16)
    ax.set_ylabel("Kodak24 の PSNR [dB]")
    ax.set_ylim(0, 57)
    ax.legend(fontsize=15, loc="upper right")
    style(ax)
    save(fig, "fig_gap")


def save_crop(img, crop, path):
    """128×128 を切り出し，最近傍で SCALE 倍に拡大して保存する．"""
    c = img[crop[0]:crop[0] + 128, crop[1]:crop[1] + 128]
    Image.fromarray(c).resize((128 * SCALE, 128 * SCALE), Image.NEAREST).save(path)


def crops(numbers):
    """復元画像の切り出しを保存し，bpp と PSNR を numbers に記録する．"""
    bl = common.theis("baselines")
    sel = {r["image"]: r for r in json.load(open(EXP / "figures" / "figure5_selection.json"))}
    kodak = dict(ex3fig.load_kodak())
    numbers["crops"] = {}
    for name in CROP_IMAGES:
        orig, r = kodak[name], sel[name]
        crop = r["crop_top_left"]
        save_crop(orig, crop, OUT / f"crop_{name}_original.png")
        info = {"reason": r["reason"], "crop": crop, "rows": {}}
        for bpp, row in zip(CROP_BPPS, r["settings"]):
            cells = {}
            for key, item in row.items():
                if key in ("3layer", "theis"):
                    rec = ex3fig.vpcae_rec(key, int(round(bpp * 64)), name)
                elif key == "cae":
                    model, setting = item["setting"].split("/")
                    rec = np.asarray(Image.open(common.THEIS_OUT / "CAE" / model / "0" / "kodak" / "reconstructions"
                                                / setting / f"{name}.png").convert("RGB"))
                else:
                    rec = (bl._jpeg if key == "jpeg" else bl._jp2)(orig, item["setting"])[0]
                p = ex3fig.psnr(orig, rec)
                assert abs(p - item["psnr"]) < 1e-6, (name, bpp, key)
                save_crop(rec, crop, OUT / f"crop_{name}_{key}_{bpp:g}.png")
                cells[key] = {"bpp": item["bpp"], "psnr": p}
            info["rows"][f"{bpp:g}"] = cells
        for arch in ("3layer", "theis"):
            rec = np.asarray(Image.open(EXP / f"ae_{arch}" / "lr0.0001_bs32" / "0" / "kodak_ae_only" / "recon" / f"{name}.png"))
            save_crop(rec, crop, OUT / f"crop_{name}_aeonly_{arch}.png")
            info[f"aeonly_{arch}"] = ex3fig.psnr(orig, rec)
        numbers["crops"][name] = info


def main():
    """図と数値を作る．"""
    OUT.mkdir(parents=True, exist_ok=True)
    setup_font()
    df, base = ex3fig.load_vpcae(), ex3fig.base_curves()
    vp = ex3fig.vpcae_curves(df)
    table = pd.read_csv(EXP / "figures" / "tables" / "metrics_at_bpp.csv")
    ae_only = pd.read_csv(EXP / "figures" / "tables" / "ae_only_kodak.csv", header=[0, 1], index_col=0)
    numbers = {"table": table.to_dict(orient="records"), "vp": vp.to_dict(orient="records"),
               "prelim": pd.read_csv(EXP / "prelim" / "results.csv").to_dict(orient="records"),
               "check": json.load(open(EXP / "prelim" / "check.json")),
               "timing": pd.read_csv(EXP / "figures" / "tables" / "timing_kodak_median.csv").to_dict(orient="records"),
               "finished": {a: [json.load(open(EXP / f"ae_{a}" / "lr0.0001_bs32" / str(s) / "finished.json"))
                                for s in (0, 1, 2)] for a in ("theis", "3layer")},
               "gap": {}}
    for arch in ("3layer", "theis"):
        c = vp[vp.arch == arch].set_index("bpp")
        numbers["gap"][arch] = {"ae_only": float(ae_only.loc[arch, ("psnr", "mean")]),
                                "ae_only_std": float(ae_only.loc[arch, ("psnr", "std")]),
                                "2.0": float(c.loc[2.0, "psnr_mean"]), "1.0": float(c.loc[1.0, "psnr_mean"])}
    fig_rd(vp, base)
    fig_curves()
    fig_gap(numbers)
    crops(numbers)
    json.dump(numbers, open(OUT / "numbers.json", "w"), indent=1, ensure_ascii=False)
    print("saved:", OUT)


if __name__ == "__main__":
    main()
