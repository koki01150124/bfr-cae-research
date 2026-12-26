"""order_022（ex007）のスライド用の図：2 bpp での VP-CAE と二値 CAE の PSNR，SSIM，MS-SSIM の棒グラフ．

保存先: outputs/ex007_div2k_theis_binary_cae/figures/slides/
    fig_bar_psnr，fig_bar_ssim，fig_bar_msssim : 指標ごとの棒グラフ（正方形）
    fig_bar_3metrics                           : 3 つの指標を横に並べた図
    fig_bar_{psnr,ssim,msssim}_prev，fig_bar_3metrics_prev : 前回の比較（report_021 の条件）だけの図
    numbers_bar.json                           : 図に載せた数値
前回の比較（report_021：ex001 の実装で約 2,500 回更新した二値 CAE）と，今回の比較（ex007：Theis らの実装で
VP-CAE の AE と同じ学習量の二値 CAE）を並べる．棒は左から二値 CAE，VP-CAE の順とし，目盛りは手法名だけとする．二値 CAE の学習が終わっていなければ学習途中の評価を斜線で示し，更新回数を明記する．
数値は ex007 の figures.py の metric_values_2bpp を用いる（棒は seed の平均，エラーバーは seed 間の標準偏差）．
図の文字は BIZ UDGothic とし，記号は半角とする．

実行例:
    .venv_pytorch/bin/python programs/slides/make_ex007_figures.py
"""

import importlib.util
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EX007_PROG = ROOT / "programs" / "ex007_div2k_theis_binary_cae"
FIG = ROOT / "outputs" / "ex007_div2k_theis_binary_cae" / "figures" / "slides"
FONT = ROOT / ".ai" / "pptx-render" / "programs" / "pptx_renderer" / "fonts" / "vendor" / "BIZUDGothic-Regular.ttf"
METRICS = {"psnr": ("PSNR [dB]", "{:.2f}", 40), "ssim": ("SSIM", "{:.3f}", 1.05), "msssim": ("MS-SSIM", "{:.3f}", 1.05)}
COLORS = {"binary_cae": "#00b894", "vpcae": "#257de0"}  # 棒の並び（左から二値 CAE，VP-CAE）
GROUPS = [("report_021", "前回の比較\n(二値CAEは\n約2,500回更新)"),
          ("ex007", "今回の比較\n(二値CAEも\n100万回更新)")]
PREV_GROUPS = [("report_021", "")]


def load_ex007_figures():
    """ex007 の figures.py を読み込む（同じ名前のモジュールとの衝突を避けるため sys.path に一時的に加える）．

    Returns:
        module: ex007 の figures モジュール．
    """
    sys.path.insert(0, str(EX007_PROG))
    spec = importlib.util.spec_from_file_location("ex007_figures", EX007_PROG / "figures.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def setup_font():
    """日本語のフォントを設定する．"""
    font_manager.fontManager.addfont(str(FONT))
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(FONT)).get_name()
    plt.rcParams["font.size"] = 17
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False
    plt.rcParams["hatch.color"] = "white"


def save(fig, stem):
    """PNG と PDF で保存する．

    Args:
        fig (matplotlib.figure.Figure): 図．
        stem (str): ファイル名（拡張子なし）．
    Returns:
        None
    """
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{stem}.{ext}", dpi=200)
    plt.close(fig)


def interim_step(rows):
    """学習途中の評価を用いている場合の更新回数を返す．

    Args:
        rows (list[dict]): metric_values_2bpp の戻り値．
    Returns:
        int | None: 更新回数（学習が終わった値なら None）．
    """
    r = next((r for r in rows if r["group"] == "ex007" and r["method"] == "binary_cae"), None)
    if r is None or "INTERIM" not in r["label"]:
        return None
    return int(r["label"].split("\n")[-1].split("k")[0]) * 1000


def draw(ax, rows, metric, step, groups=GROUPS, tick_names=None):
    """1 つの指標の棒グラフを描く．

    Args:
        ax (matplotlib.axes.Axes): 描画先．
        rows (list[dict]): metric_values_2bpp の戻り値．
        metric (str): "psnr"，"ssim"，"msssim"．
        step (int | None): 学習途中の更新回数．
        groups (list[tuple[str, str]]): 描く比較の組（名前，軸の下に書く説明）．
        tick_names (dict[str, str] | None): 手法ごとの目盛りの文字（None なら手法名だけ）．
    Returns:
        None
    """
    ylabel, fmt, ymax = METRICS[metric]
    ticks = []
    for gi, (g, gname) in enumerate(groups):
        for mi, method in enumerate(COLORS):
            r = next((r for r in rows if r["group"] == g and r["method"] == method), None)
            if r is None:
                continue
            x = gi * 2.6 + mi
            std = 0.0 if np.isnan(r[f"{metric}_std"]) else r[f"{metric}_std"]
            hatch = "//" if (g == "ex007" and method == "binary_cae" and step) else None
            ax.bar(x, r[f"{metric}_mean"], 0.85, yerr=std or None, color=COLORS[method], hatch=hatch,
                   edgecolor="white", capsize=5)
            ax.text(x, r[f"{metric}_mean"] + std + ymax * 0.01, fmt.format(r[f"{metric}_mean"]), ha="center",
                    va="bottom", fontsize=15)
            ticks.append((x, tick_names[method] if tick_names else ("VP-CAE" if method == "vpcae" else "二値CAE")))
        if gname:
            ax.text(gi * 2.6 + 0.5, -0.11, gname, transform=ax.get_xaxis_transform(), ha="center", va="top",
                    fontsize=14)
    ax.set_xticks([t[0] for t in ticks], [t[1] for t in ticks], fontsize=15 if tick_names is None else 14)
    if len(groups) == 1:
        ax.set_xlim(-0.8, 1.8)
    ax.set_ylim(0, ymax)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.3)


def legend(ax, step):
    """凡例を付ける（学習途中の値を使っている場合は斜線の説明を加える）．

    Args:
        ax (matplotlib.axes.Axes): 凡例を付ける軸．
        step (int | None): 学習途中の更新回数．
    Returns:
        None
    """
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS["binary_cae"]), plt.Rectangle((0, 0), 1, 1, color=COLORS["vpcae"])]
    labels = ["二値CAE", "VP-CAE"]
    if step:
        handles.append(plt.Rectangle((0, 0), 1, 1, facecolor=COLORS["binary_cae"], hatch="//", edgecolor="white"))
        labels.append(f"二値CAE (学習途中: {step / 1e4:g}万/100万回)")
    ax.legend(handles, labels, loc="upper left", fontsize=13, framealpha=0.9)


def main():
    """スライド用の図と数値を作る．"""
    FIG.mkdir(parents=True, exist_ok=True)
    rows = load_ex007_figures().metric_values_2bpp()
    setup_font()
    step = interim_step(rows)
    for metric in METRICS:
        fig, ax = plt.subplots(figsize=(6.4, 6.4))
        draw(ax, rows, metric, step)
        legend(ax, step)
        save(fig, f"fig_bar_{metric}")
    fig, axes = plt.subplots(1, 3, figsize=(19.2, 6.4))
    for ax, metric in zip(axes, METRICS):
        draw(ax, rows, metric, step)
    legend(axes[0], step)
    save(fig, "fig_bar_3metrics")
    for metric in METRICS:  # 前回の比較だけの図
        fig, ax = plt.subplots(figsize=(6.4, 6.4))
        draw(ax, rows, metric, None, PREV_GROUPS)
        legend(ax, None)
        save(fig, f"fig_bar_{metric}_prev")
    fig, axes = plt.subplots(1, 3, figsize=(19.2, 6.4))
    for ax, metric in zip(axes, METRICS):
        draw(ax, rows, metric, None, PREV_GROUPS)
    legend(axes[0], None)
    save(fig, "fig_bar_3metrics_prev")
    keep = [{k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in r.items()} for r in rows]
    json.dump({"interim_step": step, "rows": keep}, open(FIG / "numbers_bar.json", "w"), indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
