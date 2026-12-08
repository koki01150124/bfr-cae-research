"""order_017（report_017）のゼミ発表スライド用の図，切り出し画像，数値を作る．

保存先: outputs/ex003_kodak_vpcae_theis/ood/figures/slides/
    fig_ae_psnr     : セットごとの AE 単体の PSNR（2 構造，3 seed の平均 ± 標準偏差）
    fig_vp_psnr     : セットごとの VP-CAE の PSNR とビットレート（左: 3 層構造，右: Theis 構造）
    thumb_{セット}.png : 評価セットの例（ood_figures.py と同じ規則で選んだ画像．全体を縮小）
    crop_{セット}_{列}.png : 中央 128×128 の切り出し（3 倍に拡大，最近傍）．列は orig，ae_3layer，ae_theis，vp_3layer_1.0，vp_theis_1.0，vp_theis_2.0
    numbers.json    : スライドに載せる数値（summary.csv から）
図の文字は BIZ UDGothic，表記は「ノイズ」「乱数画像」に統一する．

実行例:
    .venv_pytorch/bin/python programs/slides/make_ex017_figures.py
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
from ood_eval import OUT, load_set  # noqa: E402
from ood_figures import pick_image, psnr  # noqa: E402

FIG = OUT / "figures" / "slides"
FONT = ROOT / ".ai" / "pptx-render" / "programs" / "pptx_renderer" / "fonts" / "vendor" / "BIZUDGothic-Regular.ttf"
SETS = [("kodak", "Kodak24\n(写真)"), ("scid", "文字・画面\n(SCID)"), ("shapes", "図形\n(合成)"),
        ("synla", "線画\n(SYNLA+)"), ("noise", "乱数画像\n(合成)")]
ARCH = {"3layer": ("3層構造", "#CC79A7"), "theis": ("Theis構造", "#009E73")}
CROPS = [("orig", None, None), ("ae_3layer", "3layer", "ae_only"), ("ae_theis", "theis", "ae_only"),
         ("vp_3layer_1.0", "3layer", "Dt64"), ("vp_theis_1.0", "theis", "Dt64"), ("vp_theis_2.0", "theis", "Dt128")]
CROP, SCALE = 128, 3


def setup_font():
    """日本語のフォントを設定する．"""
    font_manager.fontManager.addfont(str(FONT))
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(FONT)).get_name()
    plt.rcParams["font.size"] = 17
    plt.rcParams["axes.unicode_minus"] = False


def save(fig, stem):
    """PNG と PDF で保存する．"""
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{stem}.{ext}", dpi=200)
    plt.close(fig)


def style(ax):
    """軸の見た目を整える．"""
    ax.grid(color="#dddddd", lw=0.6, axis="y")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def fig_ae(summ):
    """AE 単体の PSNR の棒グラフ．"""
    fig, ax = plt.subplots(figsize=(11, 5.0))
    w = 0.38
    for i, (arch, (label, color)) in enumerate(ARCH.items()):
        g = summ[(summ.arch == arch) & (summ.condition == "ae_only")].set_index("set")
        vals = [g.loc[s, "psnr_mean"] for s, _ in SETS]
        errs = [g.loc[s, "psnr_std"] for s, _ in SETS]
        bars = ax.bar(np.arange(len(SETS)) + (i - 0.5) * w, vals, w, yerr=errs, capsize=3, color=color, label=label)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=14)
    ax.set_xticks(np.arange(len(SETS)))
    ax.set_xticklabels([l for _, l in SETS], fontsize=15)
    ax.set_ylabel("PSNR [dB]")
    ax.set_ylim(0, 56)
    ax.legend(loc="upper right", fontsize=15)
    style(ax)
    save(fig, "fig_ae_psnr")


def fig_vp(summ):
    """VP-CAE の PSNR とビットレート（構造ごと）．"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.0), sharey=True)
    colors = ["#000000", "#0072B2", "#E69F00", "#D55E00", "#999999"]
    for ax, (arch, (label, _)) in zip(axes, ARCH.items()):
        for (s, name), c in zip(SETS, colors):
            g = summ[(summ.arch == arch) & (summ.set == s) & (summ.condition != "ae_only")]
            g = g.assign(bpp=g.condition.str[2:].astype(int) / 64).sort_values("bpp")
            ax.errorbar(g.bpp, g.psnr_mean, yerr=g.psnr_std, fmt="-o", color=c, ms=6, capsize=3, lw=2,
                        label=name.replace("\n", ""))
        ax.set_title(f"VP-CAE({label})", fontsize=17)
        ax.set_xlabel("ビットレート [bpp]")
        ax.set_xticks([0.5, 1.0, 2.0])
        style(ax)
        ax.grid(color="#dddddd", lw=0.6)
    axes[0].set_ylabel("PSNR [dB]")
    axes[1].legend(fontsize=12, loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False)
    save(fig, "fig_vp_psnr")


def crops(numbers):
    """評価セットの例と，中央 128×128 の切り出しを保存する．"""
    numbers["examples"] = {}
    for s, _ in SETS:
        name = pick_image(s)
        orig = dict(load_set(s))[name]
        h, w = orig.shape[:2]
        im = Image.fromarray(orig)
        im.thumbnail((640, 640))
        im.save(FIG / f"thumb_{s}.png")
        t, l = (h - CROP) // 2, (w - CROP) // 2
        info = {"image": name, "size": [w, h]}
        for key, arch, cond in CROPS:
            img = orig if arch is None else np.asarray(Image.open(OUT / s / arch / "0" / "recon" / cond / f"{name}.png"))
            Image.fromarray(img[t:t + CROP, l:l + CROP]).resize((CROP * SCALE,) * 2, Image.NEAREST).save(
                FIG / f"crop_{s}_{key}.png")
            if arch is not None:
                info[key] = psnr(orig, img)
        numbers["examples"][s] = info


def main():
    """図と数値を作る．"""
    FIG.mkdir(parents=True, exist_ok=True)
    setup_font()
    summ = pd.read_csv(OUT / "summary.csv")
    numbers = {"summary": summ.to_dict(orient="records")}
    fig_ae(summ)
    fig_vp(summ)
    crops(numbers)
    json.dump(numbers, open(FIG / "numbers.json", "w"), indent=1, ensure_ascii=False)
    print("saved:", FIG)


if __name__ == "__main__":
    main()
