"""大学院入試のプレゼンテーション用の図と数値を作る．

図（日本語，BIZ UDGothic）と数値は slides/entrance/figures/ に保存する．
    fig_ber_cae  : CAE だけの PSNR と BER（CAE の課題のスライド用）
    fig_ber_hat_tilde : PSNR(X̂, X̃)（反転なしと反転ありの復元画像の比較）と BER（BER 0.01〜0.1．データは fig_ber と同じ）
    fig_ber_hat_tilde_label : 同じ図で，縦軸のラベルを「PSNR(X̂, X̃) [dB]」としたもの
    fig_ber      : Kodak24 の PSNR と BER（CAE と BFR-CAE，学習時 BER 0.1，50 エポック，3 seed の平均 ± 標準偏差）．
                   元データは outputs/ex0011_div2k_bfr_cae_div2kval/{cae,bfr_cae_fixed}/.../eval_kodak_last.json（report_003）
    fig_vpcae    : DIV2K Validation 100 枚，2 bpp の PSNR（通常 AE，二値 CAE，VP-CAE）．
                   元データは outputs/ex002_div2k_ae_binary_pattern/figures/slides_20261203/numbers.json（report_013）
    numbers.json : スライドに載せる数値
Theis 構造との比較の図は outputs/ex003_kodak_vpcae_theis/figures/slides/fig_rd_psnr.png（report_016）をそのまま用いる．

実行例:
    .venv_pytorch/bin/python programs/slides/make_entrance_figures.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "slides" / "entrance" / "figures"
FONT = ROOT / ".ai" / "pptx-render" / "programs" / "pptx_renderer" / "fonts" / "vendor" / "BIZUDGothic-Regular.ttf"
EX0011 = ROOT / "outputs" / "ex0011_div2k_bfr_cae_div2kval"
EX002_NUM = ROOT / "outputs" / "ex002_div2k_ae_binary_pattern" / "figures" / "slides_20261203" / "numbers.json"


def setup_font():
    """日本語のフォントを設定する．"""
    font_manager.fontManager.addfont(str(FONT))
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(FONT)).get_name()
    plt.rcParams["font.size"] = 18
    plt.rcParams["axes.unicode_minus"] = False


def save(fig, stem):
    """PNG と PDF で保存する．"""
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=200)
    plt.close(fig)


def style(ax):
    """軸の見た目を整える．"""
    ax.grid(color="#dddddd", lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def ber_curves():
    """CAE と BFR-CAE の BER ごとの PSNR（3 seed）を読む．

    Returns:
        dict[str, dict]: 手法 -> {"ber": list, "psnr": (3, nBER) の配列（PSNR(X, X̃)），
            "psnr_hat_tilde": (3, nBER) の配列（PSNR(X̂, X̃)．BER = 0 は X̃ = X̂ のため 100 と記録されている）}．
    """
    out = {}
    for m in ("cae", "bfr_cae_fixed"):
        rows, rows_ht = [], []
        for s in (0, 1, 2):
            d = json.load(open(EX0011 / m / "lc128_lr0.0001_ber0.1_bs32" / str(s) / "eval_kodak_last.json"))
            assert d["checkpoint"]["epoch"] == 50
            rows.append([r["psnr"] for r in d["results"]])
            rows_ht.append([r["psnr_hat_tilde"] for r in d["results"]])
            ber = [r["ber"] for r in d["results"]]
        out[m] = {"ber": ber, "psnr": np.array(rows), "psnr_hat_tilde": np.array(rows_ht)}
    return out


def fig_ber(curves):
    """PSNR と BER の図．"""
    fig, ax = plt.subplots(figsize=(9, 5.4))
    for m, label, color in (("cae", "CAE(ビット反転なしで学習)", "#555555"), ("bfr_cae_fixed", "BFR-CAE(ビット反転を模擬)", "#0072B2")):
        c = curves[m]
        mean, std = c["psnr"].mean(0), c["psnr"].std(0, ddof=1)
        ax.plot(c["ber"], mean, "-o", color=color, lw=2.5, ms=6, label=label)
        ax.fill_between(c["ber"], mean - std, mean + std, color=color, alpha=0.2, lw=0)
    ax.set_xlabel("通信路のビット反転率(BER)")
    ax.set_ylabel("Kodak24のPSNR [dB]")
    ax.legend(fontsize=15, loc="lower left")
    style(ax)
    save(fig, "fig_ber")


def fig_ber_hat_tilde(curves, ylabel="PSNR [dB]", stem="fig_ber_hat_tilde"):
    """PSNR(X̂, X̃)（ビット反転による復元画像の変化）と BER の図．BER = 0 は無限大のため描かない．

    Args:
        curves (dict): ber_curves の戻り値．
        ylabel (str): 縦軸のラベル．
        stem (str): 保存するファイル名（拡張子なし）．
    """
    fig, ax = plt.subplots(figsize=(9, 5.4))
    for m, label, color in (("cae", "CAE", "#555555"), ("bfr_cae_fixed", "BFR-CAE", "#0072B2")):
        c = curves[m]
        ber = np.array(c["ber"])[1:]
        v = c["psnr_hat_tilde"][:, 1:]
        assert c["ber"][0] == 0.0 and np.all(c["psnr_hat_tilde"][:, 0] == 100.0)
        mean, std = v.mean(0), v.std(0, ddof=1)
        ax.plot(ber, mean, "-o", color=color, lw=2.5, ms=6, label=label)
        ax.fill_between(ber, mean - std, mean + std, color=color, alpha=0.2, lw=0)
    ax.set_xlim(0, 0.105)
    ax.set_xticks(np.arange(0, 0.101, 0.02))
    ax.set_xlabel("通信路のビット反転確率(BER)")
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=15, loc="upper right")
    style(ax)
    save(fig, stem)


def fig_ber_cae(curves):
    """CAE だけの PSNR と BER の図（CAE の課題のスライド用）．"""
    fig, ax = plt.subplots(figsize=(9, 5.4))
    c = curves["cae"]
    mean, std = c["psnr"].mean(0), c["psnr"].std(0, ddof=1)
    ax.plot(c["ber"], mean, "-o", color="#555555", lw=2.5, ms=6, label="CAE")
    ax.fill_between(c["ber"], mean - std, mean + std, color="#555555", alpha=0.2, lw=0)
    ax.annotate("", xy=(0.1, mean[-1]), xytext=(0.1, mean[0]), arrowprops=dict(arrowstyle="<->", color="#D55E00", lw=2))
    ax.text(0.097, (mean[0] + mean[-1]) / 2, f"{mean[0] - mean[-1]:.2f} dB低下", ha="right", va="center", color="#D55E00",
            fontsize=18)
    ax.axhline(mean[0], color="#999999", ls=":", lw=1.2)
    ax.set_xlabel("通信路のビット反転率(BER)")
    ax.set_ylabel("Kodak24のPSNR [dB]")
    ax.set_ylim(21.8, 24.9)
    ax.legend(fontsize=15, loc="lower left")
    style(ax)
    save(fig, "fig_ber_cae")


def fig_vpcae(n):
    """通常 AE，二値 CAE，VP-CAE の PSNR の棒グラフ．"""
    m = n["methods"]
    vals = [m["ae"]["psnr"], m["cae"]["psnr"], m["bp_main_v0.0156_lam0"]["psnr"]]
    labels = ["通常AE\n(量子化なし)", "二値CAE\n(BFR-CAEの量子化)", "VP-CAE\n(提案)"]
    colors = ["#999999", "#0072B2", "#009E73"]
    fig, ax = plt.subplots(figsize=(8, 5.4))
    bars = ax.bar(range(3), vals, color=colors, width=0.62)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:.2f}", ha="center", va="bottom", fontsize=18)
    ax.set_xticks(range(3))
    ax.set_xticklabels(labels, fontsize=16)
    ax.set_ylabel("PSNR [dB]")
    ax.set_ylim(23, 26.3)
    ax.set_title("縦軸は23 dBから表示", fontsize=13, loc="right")
    style(ax)
    ax.grid(axis="x", visible=False)
    save(fig, "fig_vpcae")
    return vals


def main():
    """図と数値を作る．"""
    OUT.mkdir(parents=True, exist_ok=True)
    setup_font()
    curves = ber_curves()
    fig_ber(curves)
    fig_ber_cae(curves)
    fig_ber_hat_tilde(curves)
    with plt.rc_context({"mathtext.fontset": "cm"}):  # 太字の X をスライドの数式と同じセリフ体にする
        fig_ber_hat_tilde(curves, r"PSNR$(\hat{\mathbf{X}},\tilde{\mathbf{X}})$ [dB]", "fig_ber_hat_tilde_label")
    n = json.load(open(EX002_NUM))
    vals = fig_vpcae(n)
    num = {"ber": {m: {"psnr_ber0": float(c["psnr"][:, 0].mean()), "psnr_ber0.1": float(c["psnr"][:, -1].mean()),
                       "drop": float((c["psnr"][:, 0] - c["psnr"][:, -1]).mean()),
                       "psnr_hat_tilde_ber0.01": float(c["psnr_hat_tilde"][:, 1].mean()),
                       "psnr_hat_tilde_ber0.1": float(c["psnr_hat_tilde"][:, -1].mean())} for m, c in curves.items()},
           "vpcae": {"ae": vals[0], "binary_cae": vals[1], "vpcae": vals[2],
                     "vpcae_main_1_8": n["methods"]["bp_main_lam0"]["psnr"],
                     "wins": n["paired"]["bp_main_v0.0156_lam0"]["wins"]}}
    json.dump(num, open(OUT / "numbers.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(num, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
