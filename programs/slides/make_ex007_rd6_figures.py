"""order_028：二値 CAE と VP-CAE の 6 点（0.25〜2 bpp）のレート・歪み曲線（スライド用の日本語版と論文用の英語版）．

入力（読み込むだけ）:
    outputs/ex007_div2k_theis_binary_cae/figures/rd6/table_rd.csv : ex007 の figures.py --rd6 が作る表（3 seed の平均と標準偏差）
    theis-cae の outputs/ex001_kodak_cae/figures/curves.csv        : 参考の手法の曲線
保存先: outputs/ex007_div2k_theis_binary_cae/figures/rd6/slides/（日本語），同 paper/（英語）
    fig_rd6_{psnr,ssim,msssim}      : 二値 CAE と VP-CAE の 2 本
    fig_rd6_refs_{psnr,ssim,msssim} : 参考の手法を加えた図
点は 3 seed の平均，エラーバーは標準偏差であり，点の間は直線で結ぶ（曲線の当てはめはしない）．

実行例:
    .venv_pytorch/bin/python programs/slides/make_ex007_rd6_figures.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RD6 = ROOT / "outputs" / "ex007_div2k_theis_binary_cae" / "figures" / "rd6"
CURVES = Path("/home/user/workspace/theis-cae/outputs/ex001_kodak_cae/figures/curves.csv")  # 読み取りのみ
FONT = ROOT / ".ai" / "pptx-render" / "programs" / "pptx_renderer" / "fonts" / "vendor" / "BIZUDGothic-Regular.ttf"
METRICS = {"psnr": "PSNR [dB]", "ssim": "SSIM", "msssim": "MS-SSIM"}
METHODS = [  # (表の手法名，日本語，英語，色，印)
    ("binary_cae", "二値CAE", "Binary CAE", "#257de0", "^"),
    ("vpcae", "VP-CAE", "VP-CAE", "#009E73", "o"),
]
REFERENCES = [  # (curves.csv の名前，凡例，色，線種)
    ("CAE (ensemble) [ours]", "CAE", "#000000", "--"),
    ("JPEG 2000 [ours]", "JPEG 2000", "#e6b300", "--"),
    ("JPEG (4:2:0, optimized) [ours]", "JPEG", "#ff0000", "--"),
    ("Toderici et al. (2016b) [paper]", "Toderici et al.", "#8c8c8c", ":"),
]
LANGS = {  # 保存先，横軸のラベル，文字の大きさ
    "ja": ("slides", "ビットレート [bpp]", 20),
    "en": ("paper", "Bit rate [bpp]", 14),
}


def draw(rd, curves, metric, lang, refs):
    """1 つの指標のレート・歪み曲線を描いて保存する．

    Args:
        rd (pd.DataFrame): table_rd.csv．
        curves (pd.DataFrame): curves.csv．
        metric (str): "psnr"，"ssim"，"msssim"．
        lang (str): "ja" または "en"．
        refs (bool): 参考の手法を加えるか．
    Returns:
        None
    """
    sub, xlabel, size = LANGS[lang]
    fig, ax = plt.subplots(figsize=(6.4, 6.4))
    for method, ja, en, color, marker in METHODS:
        r = rd[rd.method == method].sort_values("bpp")
        ax.errorbar(r.bpp, r[f"{metric}_mean"], yerr=r[f"{metric}_std"], color=color, marker=marker, lw=2.4, ms=9,
                    capsize=4, label=ja if lang == "ja" else en, zorder=3)
    for name, label, color, ls in REFERENCES if refs else []:
        c = curves[(curves.curve == name) & (curves.metric == metric)].sort_values("bpp")
        c = c[c.bpp <= 2.1]
        ax.plot(c.bpp, c.value, color=color, ls=ls, lw=1.8, label=label)
    ax.set_xlim(0, 2.1)
    ax.set_xticks([0, 0.5, 1, 1.5, 2])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(METRICS[metric])
    ax.grid(alpha=0.3)
    if refs:  # 線と重ならないように図の上に置く．自分の 2 手法を先に並べる
        handles, labels = ax.get_legend_handles_labels()
        order = sorted(range(len(labels)), key=lambda i: labels[i] in {x[1] for x in REFERENCES})
        ax.legend([handles[i] for i in order], [labels[i] for i in order], loc="lower center", ncol=3,
                  bbox_to_anchor=(0.45, 1.0), fontsize=size * 0.72, frameon=False, columnspacing=1.0, handlelength=1.6)
    else:
        ax.legend(loc="lower right", fontsize=size * 0.9, framealpha=0.9)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(RD6 / sub / f"fig_rd6_{'refs_' if refs else ''}{metric}.{ext}", dpi=200)
    plt.close(fig)


def main():
    """日本語版と英語版の図を作る．"""
    rd, curves = pd.read_csv(RD6 / "table_rd.csv"), pd.read_csv(CURVES)
    assert len(rd) == 12 and (rd.n_seeds == 3).all()
    font_manager.fontManager.addfont(str(FONT))
    family = {"ja": font_manager.FontProperties(fname=str(FONT)).get_name(), "en": "DejaVu Sans"}
    for lang, (sub, _, size) in LANGS.items():
        (RD6 / sub).mkdir(parents=True, exist_ok=True)
        plt.rcParams.update({"font.family": family[lang], "font.size": size, "axes.unicode_minus": False,
                             "axes.spines.top": False, "axes.spines.right": False})
        for metric in METRICS:
            for refs in (False, True):
                draw(rd, curves, metric, lang, refs)


if __name__ == "__main__":
    main()
