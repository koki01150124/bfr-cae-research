"""order_026：report_018 のスライド用の図（D̃ と PSNR，SSIM，MS-SSIM）の縦軸から「(Kodak24)」を外した版を作る．

make_ex018_figures.py（変更しない）の関数（setup_font，load_table，ae_only，scatter_dt，save）をそのまま使い，
縦軸のラベルだけを変える．値，配色，フォント，大きさは元の図と同じである．
保存先: outputs/ex0031_kodak_vpcae_theis_large_dt/figures/slides/
    fig_quality3_nokodak                         : 3 つの指標を横に並べた図（元: fig_quality3）
    fig_psnr_nokodak，fig_ssim_nokodak，fig_msssim_nokodak : 1 指標ずつの図（元: fig_psnr，fig_ssim，fig_msssim）
    fig_rd_nokodak                               : ビットレートと PSNR（CAE，JPEG 2000，JPEG と比較．元: fig_rd）．
                                                   元の fig_rd をそのまま呼び，縦軸のラベルの「 (Kodak24)」を外し，
                                                   凡例の「VP-CAE (Theis構造)」を「VP-CAE」にする

実行例:
    .venv_pytorch/bin/python programs/slides/make_ex018_figures_nokodak.py
"""

import importlib.util
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402

SRC = Path(__file__).resolve().parent / "make_ex018_figures.py"


def load_original():
    """元のプログラム make_ex018_figures.py をモジュールとして読み込む．

    Returns:
        module: make_ex018_figures．
    """
    spec = importlib.util.spec_from_file_location("make_ex018_figures", SRC)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def draw_metric(m, ax, t, ae, col, ylabel, fmt):
    """元の draw_metric と同じ図を，縦軸に「(Kodak24)」を付けずに描く．

    Args:
        m (module): make_ex018_figures．
        ax (matplotlib.axes.Axes): 軸．
        t (pd.DataFrame): load_table の表．
        ae (dict[str, float]): AE 単体の psnr，ssim，msssim．
        col (str): 指標の列名．
        ylabel (str): 縦軸の名前．
        fmt (str): 凡例の AE 単体の値の書式．
    Returns:
        None
    """
    m.scatter_dt(ax, t, col)
    ax.axhline(ae[col], color=m.C_AE, ls="--", lw=1.5, label=f"AE単体 ({fmt.format(ae[col])})")
    ax.set_ylabel(ylabel)
    ax.legend(loc="lower right")


def fig_rd_nokodak(m, t, ae):
    """元の fig_rd を，縦軸のラベルから「 (Kodak24)」を外し，凡例の「VP-CAE (Theis構造)」を「VP-CAE」にして，
    保存名に _nokodak を付けて呼ぶ．

    Args:
        m (module): make_ex018_figures．
        t (pd.DataFrame): load_table の表．
        ae (dict[str, float]): AE 単体の指標．
    Returns:
        None
    """
    orig_ylabel, orig_save, orig_plot = Axes.set_ylabel, m.save, Axes.plot
    Axes.set_ylabel = lambda ax, label, *a, **k: orig_ylabel(ax, label.replace(" (Kodak24)", ""), *a, **k)
    Axes.plot = lambda ax, *a, **k: orig_plot(ax, *a, **{**k, **({"label": "VP-CAE"} if k.get("label") ==
                                                                    "VP-CAE (Theis構造)" else {})})
    m.save = lambda fig, stem: orig_save(fig, f"{stem}_nokodak")
    try:
        m.fig_rd(t, ae)
    finally:
        Axes.set_ylabel, m.save, Axes.plot = orig_ylabel, orig_save, orig_plot


def main():
    """3 つを並べた図と，1 指標ずつの図を作る．"""
    m = load_original()
    m.setup_font()
    t, ae = m.load_table(), m.ae_only()
    fig, axes = plt.subplots(1, 3, figsize=(19.2, 6.4))
    for ax, (col, ylabel, fmt) in zip(axes, m.METRICS):
        draw_metric(m, ax, t, ae, col, ylabel, fmt)
    m.save(fig, "fig_quality3_nokodak")
    for col, ylabel, fmt in m.METRICS:
        fig, ax = plt.subplots(figsize=(6.4, 6.4))
        draw_metric(m, ax, t, ae, col, ylabel, fmt)
        m.save(fig, f"fig_{col}_nokodak")
    fig_rd_nokodak(m, t, ae)
    print(f"[figures] {m.FIG}")


if __name__ == "__main__":
    main()
