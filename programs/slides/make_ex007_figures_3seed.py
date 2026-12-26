"""order_022（履歴 15）：VP-CAE を 3 seed の平均で示す，2 bpp の棒グラフ（スライド用）．

make_ex007_figures.py（変更しない）の描画関数と，ex007 の metric_values_2bpp の数値を用いる．
棒は seed の平均，エラーバーは seed 間の標準偏差である．
保存先: outputs/ex007_div2k_theis_binary_cae/figures/slides/
    fig_bar_{psnr,ssim,msssim,3metrics}_3seed      : 二値 CAE（約 2,500 回更新，3 seed）と VP-CAE（3 seed）
    fig_bar_{psnr,ssim,msssim,3metrics}_equal      : 二値 CAE（100 万回更新，学習が終わった seed だけ）と VP-CAE（3 seed）
    numbers_bar_3seed.json                         : 図に載せた数値

実行例:
    .venv_pytorch/bin/python programs/slides/make_ex007_figures_3seed.py
"""

import json

import make_ex007_figures as base
import matplotlib.pyplot as plt
import numpy as np


def pick(rows, group, method):
    """指定した比較の組と手法の行を返す．

    Args:
        rows (list[dict]): metric_values_2bpp の戻り値．
        group (str): "report_021" または "ex007"．
        method (str): "vpcae" または "binary_cae"．
    Returns:
        dict: 該当する行．
    """
    return next(r for r in rows if r["group"] == group and r["method"] == method)


def legend(ax, binary_label, vp_label):
    """手法名だけの凡例を図の上に付ける（学習量と seed 数は図に書かない．履歴 16）．

    Args:
        ax (matplotlib.axes.Axes): 凡例を付ける軸．
        binary_label (str): 二値 CAE の説明．
        vp_label (str): VP-CAE の説明．
    Returns:
        None
    """
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in base.COLORS.values()]
    ax.legend(handles, [binary_label, vp_label], loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=15,
              frameon=False, ncol=2)


def make(rows, suffix, binary_label, vp_label):
    """指標ごとの図と，3 つの指標を並べた図を作る．

    Args:
        rows (list[dict]): 二値 CAE と VP-CAE の 2 行（group は "sel"）．
        suffix (str): ファイル名の末尾．
        binary_label (str): 凡例の二値 CAE の説明．
        vp_label (str): 凡例の VP-CAE の説明．
    Returns:
        None
    """
    groups = [("sel", "")]
    for metric in base.METRICS:
        fig, ax = plt.subplots(figsize=(6.4, 6.4))
        base.draw(ax, rows, metric, None, groups)
        legend(ax, binary_label, vp_label)
        base.save(fig, f"fig_bar_{metric}_{suffix}")
    fig, axes = plt.subplots(1, 3, figsize=(19.2, 6.4))
    for ax, metric in zip(axes, base.METRICS):
        base.draw(ax, rows, metric, None, groups)
    legend(axes[1], binary_label, vp_label)
    base.save(fig, f"fig_bar_3metrics_{suffix}")


def main():
    """2 種類の比較の図と数値を作る．"""
    rows = base.load_ex007_figures().metric_values_2bpp()
    base.setup_font()
    vp, prev, equal = pick(rows, "ex007", "vpcae"), pick(rows, "report_021", "binary_cae"), pick(rows, "ex007", "binary_cae")
    assert vp["n_seeds"] == 3 and prev["n_seeds"] == 3 and "INTERIM" not in equal["label"]
    make([{**prev, "group": "sel"}, {**vp, "group": "sel"}], "3seed", "二値CAE", "VP-CAE")
    make([{**equal, "group": "sel"}, {**vp, "group": "sel"}], "equal", "二値CAE", "VP-CAE")
    keep = {name: {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in r.items()}
            for name, r in (("vpcae", vp), ("binary_cae_2500", prev), ("binary_cae_1M", equal))}
    json.dump(keep, open(base.FIG / "numbers_bar_3seed.json", "w"), indent=2, ensure_ascii=False)
    print(json.dumps(keep, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
