"""order_022：VP-CAE と Theis 構造の二値 CAE の比較の図と表（ビット反転なし，Kodak24）．

出力（outputs/ex007_div2k_theis_binary_cae/figures/）:
    table_rd.csv            : 手法 × ビットレートごとの bpp，PSNR，SSIM，MS-SSIM（3 seed の平均と標準偏差）
    table_per_seed.csv      : 手法 × ビットレート × seed ごとの平均
    fig_learning_curves     : 二値 CAE の検証 PSNR の推移（C ごと，3 seed の平均と標準偏差）
    fig_learning_curves_loss: 二値 CAE の学習損失と検証損失（MSE）の推移（C ごと，3 seed の平均と最小〜最大）
    fig_rd_{psnr,ssim,msssim}: レート歪み曲線（CAE 論文の Figure 4 と同じ形式．参考の曲線を重ねる）
    fig_per_image_psnr      : 画像ごとの PSNR（横軸 VP-CAE，縦軸 二値 CAE．3 seed の平均）
    fig_psnr_2bpp           : 2 bpp での画像ごとの PSNR の比較（ドットプロット）．二値 CAE の学習が終わっていなければ，
                              学習途中の重みの評価（kodak_interim/）を用い，更新回数を図に明記する
    fig_psnr_2bpp_report021 : report_021（ex006）の BER 0 の結果で同じ形式の図（VP-CAE（seed 0）と ex0011 の二値 CAE
                              （ex001 の構造，約 2,500 更新，3 seed））．ex006 の sweep.csv を読むだけで変更しない
    fig_metrics_bar_2bpp    : 2 bpp の PSNR，SSIM，MS-SSIM の棒グラフ（report_021 の条件と ex007 の条件の 2 組．
                              ex007 の二値 CAE は学習が終わるまで学習途中の評価を用い，凡例に明記する）
    fig_recon_{画像名}      : 復元画像の拡大（ex003 の Figure 5 と同じ 3 枚，同じ拡大位置．seed 0）
    fig_recon_full_{画像名} : 復元画像の全体（seed 0）
--rd6（order_028）を付けると，0.75，1.5 bpp を加えた 6 点の図と表を figures/rd6/ に作る（report_022 が参照する 4 点の図は
変更しない．2 bpp だけの図は作らない．レート歪み曲線は programs/slides/make_ex007_rd6_figures.py で作る）．
図のラベルは英語．学習や評価が終わっていない条件は図から除く（途中の結果でも作れる）．
参考の曲線は theis-cae の outputs/ex001_kodak_cae/figures/curves.csv を読み込むだけで，変更しない．

実行例:
    .venv_pytorch/bin/python programs/ex007_div2k_theis_binary_cae/figures.py [--rd6]
"""

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ext import EX003_OUT, EX006_OUT, OUTPUT_ROOT, PROJECT_ROOT, THEIS_OUT  # noqa: E402

FIG = OUTPUT_ROOT / "figures"
KODAK = PROJECT_ROOT / "datasets" / "raw" / "kodak"
BITS = [16, 32, 64, 128]   # 1 位置あたりのビット数（D̃ = C）
BITS_RD6 = [16, 32, 48, 64, 96, 128]   # order_028：0.75，1.5 bpp を加えた 6 点
SEEDS = [0, 1, 2]
RECON_SEED = 0
CROP = 128
METRICS = {"psnr": "PSNR [dB]", "ssim": "SSIM", "msssim": "MS-SSIM"}
STYLE = {  # ex006 と同じ配色
    "vpcae": ("VP-CAE (two-stage)", "#257de0", "o", "-"),
    "binary_cae": ("Binary CAE (Theis arch.)", "#00b894", "^", "-."),
}
REFERENCES = [  # (curves.csv の名前，凡例，色，線種)
    ("CAE (ensemble) [ours]", "CAE (Theis et al., reproduced)", "#f47230", "--"),
    ("CAE (ensemble) [paper]", "CAE (Theis et al., paper)", "#f47230", ":"),
    ("Toderici et al. (2016b) [paper]", "Toderici et al. (paper)", "#9b59b6", ":"),
    ("JPEG (4:2:0, optimized) [ours]", "JPEG (4:2:0, optimized)", "#ee7fac", "--"),
    ("JPEG 2000 [ours]", "JPEG 2000", "#8c8c8c", "--"),
]
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


def result_path(method, bits, seed):
    """評価結果（summary.json，per_image.csv）のあるディレクトリを返す．

    Args:
        method (str): "vpcae" または "binary_cae"．
        bits (int): 1 位置あたりのビット数．
        seed (int): seed．
    Returns:
        Path: kodak/ の親（VP-CAE は summary.json もこの直下）．
    """
    if method == "vpcae":
        return OUTPUT_ROOT / "vpcae" / f"Dt{bits}" / str(seed)
    return OUTPUT_ROOT / "binary_cae" / f"C{bits}_lr0.0001_bs32" / str(seed)


def load_summary(method, bits, seed):
    """1 条件の Kodak24 の平均を読む．

    Args:
        method (str): 手法．
        bits (int): ビット数．
        seed (int): seed．
    Returns:
        dict | None: summary.json の内容．評価されていなければ None．
    """
    d = result_path(method, bits, seed)
    path = d / "summary.json" if method == "vpcae" else d / "kodak" / "summary.json"
    return json.load(open(path)) if path.exists() else None


def per_seed_table():
    """手法 × ビット数 × seed の平均の表を作る．

    Returns:
        pd.DataFrame: method，bits，seed，bpp，psnr，ssim，msssim，msssim_nan．
    """
    rows = []
    for method in STYLE:
        for bits in BITS:
            for seed in SEEDS:
                s = load_summary(method, bits, seed)
                if s is not None:
                    rows.append({"method": method, "bits": bits, "seed": seed,
                                 **{k: s[k] for k in ("bpp", "psnr", "ssim", "msssim", "msssim_nan")}})
    return pd.DataFrame(rows, columns=["method", "bits", "seed", "bpp", "psnr", "ssim", "msssim", "msssim_nan"])


def rd_table(per_seed):
    """3 seed の平均と標準偏差の表を作る．

    Args:
        per_seed (pd.DataFrame): per_seed_table の戻り値．
    Returns:
        pd.DataFrame: method，bits，bpp，n_seeds，{psnr,ssim,msssim}_{mean,std}．
    """
    if per_seed.empty:
        return pd.DataFrame()
    g = per_seed.groupby(["method", "bits"])
    out = g["bpp"].mean().rename("bpp").to_frame()
    out["n_seeds"] = g.size()
    for k in METRICS:
        out[f"{k}_mean"] = g[k].mean()
        out[f"{k}_std"] = g[k].std(ddof=1)
    return out.reset_index()


def save(fig, stem):
    """図を PNG と PDF で保存する．

    Args:
        fig (matplotlib.figure.Figure): 図．
        stem (str): 保存名（拡張子なし）．
    Returns:
        None
    """
    fig.tight_layout()
    fig.savefig(FIG / f"{stem}.png", dpi=200)
    fig.savefig(FIG / f"{stem}.pdf")
    plt.close(fig)


def fig_learning_curves():
    """二値 CAE の検証 PSNR の推移（C ごと，seed の平均と標準偏差）を描く．"""
    fig, ax = plt.subplots(figsize=(6.4, 6.4))
    cmap = plt.get_cmap("viridis")
    for i, bits in enumerate(BITS):
        logs = []
        for seed in SEEDS:
            p = result_path("binary_cae", bits, seed) / "log.json"
            if p.exists():
                logs.append(json.load(open(p)))
        if not logs:
            continue
        n = min(len(lg["val_psnr"]) for lg in logs)
        steps = np.array(logs[0]["step"][:n]) / 1e6
        v = np.array([lg["val_psnr"][:n] for lg in logs])
        color = cmap(i / (len(BITS) - 1) * 0.9)
        ax.plot(steps, v.mean(0), color=color, label=f"C = {bits} ({bits / 64:g} bpp, {len(logs)} seed)")
        if len(logs) > 1:
            ax.fill_between(steps, v.mean(0) - v.std(0, ddof=1), v.mean(0) + v.std(0, ddof=1), color=color, alpha=0.25)
    ax.set_xlabel("Updates [$10^6$]")
    ax.set_ylabel("Validation PSNR [dB] (DIV2K valid patches)")
    ax.set_title("Binary CAE (Theis arch.): learning curves")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    save(fig, "fig_learning_curves")


def fig_learning_curves_loss():
    """二値 CAE の学習損失と検証損失（MSE）の推移（C ごと，seed の平均と最小〜最大）を描く．"""
    fig, ax = plt.subplots(figsize=(6.4, 6.4))
    cmap = plt.get_cmap("viridis")
    for i, bits in enumerate(BITS):
        paths = [result_path("binary_cae", bits, seed) / "log.json" for seed in SEEDS]
        logs = [json.load(open(p)) for p in paths if p.exists()]
        if not logs:
            continue
        n = min(len(lg["val_loss"]) for lg in logs)
        steps = np.array(logs[0]["step"][1:n]) / 1e6  # 初期値（0 更新）は損失が桁違いに大きいため除く
        color = cmap(i / (len(BITS) - 1) * 0.9)
        for key, ls in (("train_loss", "--"), ("val_loss", "-")):
            v = np.array([lg[key][1:n] for lg in logs])
            ax.plot(steps, v.mean(0), color=color, ls=ls, lw=1.3)
            if len(logs) > 1:
                ax.fill_between(steps, v.min(0), v.max(0), color=color, alpha=0.15, lw=0)
        ax.plot([], [], color=color, label=f"C = {bits} ({bits / 64:g} bpp)")
    ax.plot([], [], color="gray", ls="--", label="Training")
    ax.plot([], [], color="gray", ls="-", label="Validation")
    ax.set_yscale("log")
    ax.set_xlabel("Updates [$10^6$]")
    ax.set_ylabel("Loss (MSE, pixel range 0-1)")
    ax.set_title("Binary CAE (Theis arch.): loss curves")
    ax.grid(alpha=0.3, which="both")
    ax.legend(loc="upper right", ncol=2, fontsize=9)
    save(fig, "fig_learning_curves_loss")


def fig_rd(rd, metric):
    """レート歪み曲線を描く（CAE 論文の Figure 4 と同じ形式）．

    Args:
        rd (pd.DataFrame): rd_table の戻り値．
        metric (str): "psnr"，"ssim"，"msssim"．
    Returns:
        None
    """
    fig, ax = plt.subplots(figsize=(6.4, 6.4))
    curves = pd.read_csv(THEIS_OUT / "figures" / "curves.csv")
    for name, label, color, ls in REFERENCES:
        c = curves[(curves["curve"] == name) & (curves["metric"] == metric)].sort_values("bpp")
        c = c[c["bpp"] <= 2.2]
        ax.plot(c["bpp"], c["value"], color=color, ls=ls, lw=1.2, alpha=0.8, label=label)
    for method, (label, color, marker, ls) in STYLE.items():
        r = rd[rd["method"] == method].sort_values("bpp") if not rd.empty else rd
        if r.empty:
            continue
        ax.errorbar(r["bpp"], r[f"{metric}_mean"], yerr=r[f"{metric}_std"].fillna(0), color=color, marker=marker,
                    ls=ls, lw=2, ms=7, capsize=3, label=f"{label} (mean ± std)")
    ax.set_xlabel("Bit rate [bpp]")
    ax.set_ylabel(METRICS[metric])
    ax.set_xlim(0, 2.2)
    ax.set_title(f"Kodak24, no bit errors: {METRICS[metric].split(' ')[0]}")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)
    save(fig, f"fig_rd_{metric}")


def per_image_mean(method, bits):
    """画像ごとの PSNR の seed 平均を返す．

    Args:
        method (str): 手法．
        bits (int): ビット数．
    Returns:
        pd.Series | None: 画像名 → PSNR．評価済みの seed が無ければ None．
    """
    dfs = [pd.read_csv(p).set_index("image")["psnr"] for seed in SEEDS
           if (p := result_path(method, bits, seed) / "kodak" / "per_image.csv").exists()]
    return pd.concat(dfs, axis=1).mean(axis=1) if dfs else None


def fig_per_image_psnr():
    """画像ごとの PSNR を VP-CAE（横軸）と二値 CAE（縦軸）で比べる散布図を描く．"""
    fig, ax = plt.subplots(figsize=(6.4, 6.4))
    cmap = plt.get_cmap("viridis")
    lo, hi = np.inf, -np.inf
    for i, bits in enumerate(BITS):
        vp, bc = per_image_mean("vpcae", bits), per_image_mean("binary_cae", bits)
        if vp is None or bc is None:
            continue
        x, y = vp.loc[bc.index], bc
        win = int((y > x).sum())
        ax.scatter(x, y, color=cmap(i / (len(BITS) - 1) * 0.9), s=25,
                   label=f"{bits / 64:g} bpp (binary > VP: {win}/{len(y)})")
        lo, hi = min(lo, x.min(), y.min()), max(hi, x.max(), y.max())
    if np.isfinite(lo):
        ax.plot([lo - 1, hi + 1], [lo - 1, hi + 1], color="gray", lw=1, ls="--")
    ax.set_xlabel("VP-CAE PSNR [dB]")
    ax.set_ylabel("Binary CAE PSNR [dB]")
    ax.set_title("Per-image PSNR on Kodak24 (mean of seeds)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)
    save(fig, "fig_per_image_psnr")


def recon(method, bits, name):
    """seed 0 の復元画像と PSNR を読む．

    Args:
        method (str): 手法．
        bits (int): ビット数．
        name (str): 画像名．
    Returns:
        tuple[np.ndarray, float] | None: (復元画像 (H,W,3)，PSNR)．無ければ None．
    """
    d = result_path(method, bits, RECON_SEED) / "kodak"
    if not (d / "recon" / f"{name}.png").exists():
        return None
    psnr = pd.read_csv(d / "per_image.csv").set_index("image").loc[name, "psnr"]
    return np.asarray(Image.open(d / "recon" / f"{name}.png").convert("RGB")), psnr


def fig_recon(sel, full):
    """1 枚の画像について，2 手法 × 各ビットレートの復元画像を並べる．

    Args:
        sel (dict): ex003 の figure5_selection.json の 1 要素（image，crop_top_left）．
        full (bool): True なら画像全体，False なら 128×128 の拡大．
    Returns:
        None
    """
    name, (top, left) = sel["image"], sel["crop_top_left"]
    orig = np.asarray(Image.open(KODAK / f"{name}.png").convert("RGB"))
    cut = (lambda im: im) if full else (lambda im: im[top:top + CROP, left:left + CROP])
    size = 3.2 if full else 2.6
    fig, axes = plt.subplots(2, len(BITS) + 1, figsize=(size * (len(BITS) + 1), size * 2 * (0.75 if full else 1)))
    for r, method in enumerate(STYLE):
        ax = axes[r, 0]
        ax.imshow(orig if (full or r == 1) else cut(orig), interpolation="nearest")
        if r == 1 or full:
            ax.add_patch(Rectangle((left, top), CROP, CROP, fill=False, ec="yellow", lw=1.5))
        ax.set_title(f"Original ({name})" if r == 0 else "Crop position", fontsize=9)
        for j, bits in enumerate(BITS, start=1):
            ax = axes[r, j]
            got = recon(method, bits, name)
            if got is None:
                ax.text(0.5, 0.5, "not yet", ha="center", va="center", transform=ax.transAxes)
            else:
                ax.imshow(cut(got[0]), interpolation="nearest")
            sub = "" if got is None else f"{got[1]:.2f} dB"
            ax.set_title(f"{STYLE[method][0].split(' (')[0]} {bits / 64:g} bpp\n{sub}", fontsize=9)
    for ax in axes.flat:
        ax.set_xticks([]), ax.set_yticks([])
    save(fig, f"fig_recon_full_{name}" if full else f"fig_recon_{name}")


def binary_2bpp_psnr():
    """2 bpp の二値 CAE の画像ごとの PSNR を読む（学習済みの seed の平均．無ければ学習途中の評価）．

    Returns:
        tuple[pd.Series, str] | None: (画像名 → PSNR，凡例の説明)．どちらも無ければ None．
    """
    final = [seed for seed in SEEDS if (result_path("binary_cae", 128, seed) / "kodak" / "per_image.csv").exists()]
    if final:
        return per_image_mean("binary_cae", 128), f"1M updates, {len(final)} seed"
    interim = sorted(result_path("binary_cae", 128, seed) / "kodak_interim" for seed in SEEDS
                     if (result_path("binary_cae", 128, seed) / "kodak_interim" / "summary.json").exists())
    if not interim:
        return None
    d = interim[0]
    step = json.load(open(d / "summary.json"))["step"]
    return pd.read_csv(d / "per_image.csv").set_index("image")["psnr"], f"INTERIM: {step:,} of 1M updates, seed {d.parent.name}"


def fig_psnr_2bpp():
    """2 bpp での VP-CAE と二値 CAE の画像ごとの PSNR を点と線（ドットプロット）で比べる．"""
    vp = [pd.read_csv(p).set_index("image")["psnr"] for seed in SEEDS
          if (p := result_path("vpcae", 128, seed) / "kodak" / "per_image.csv").exists()]
    got = binary_2bpp_psnr()
    if not vp or got is None:
        return
    bc, note = got
    dot_plot(pd.concat(vp, axis=1), bc, note, "", "fig_psnr_2bpp")


def fig_psnr_2bpp_report021():
    """report_021（ex006）の BER 0 の VP-CAE と ex0011 の二値 CAE の画像ごとの PSNR を比べる．"""
    vp = pd.read_csv(EX006_OUT / "vpcae" / "0" / "sweep.csv").query("ber == 0").set_index("image")["psnr"]
    bcs = [pd.read_csv(p).query("ber == 0").set_index("image")["psnr"] for seed in SEEDS
           if (p := EX006_OUT / "binary_cae" / str(seed) / "sweep.csv").exists()]
    bc_df = pd.concat(bcs, axis=1)
    note = f"ex001 impl., ~2,500 updates, {len(bcs)} seed"
    dot_plot(vp.to_frame(), bc_df.mean(axis=1), note, "report_021 (ex006), ", "fig_psnr_2bpp_report021",
             bc_std=bc_df.std(axis=1, ddof=1), vp_note="Theis impl. AE 1M updates, seed 0")


def metric_values_2bpp():
    """2 bpp の 4 つの棒（2 組 × 2 手法）の Kodak24 の平均を集める．

    Returns:
        list[dict]: group，method，label，n_seeds，{psnr,ssim,msssim}_{mean,std}（std は seed 間．1 seed なら NaN）．
    """
    def stats(per_seed, group, method, label):
        df = pd.DataFrame(per_seed)
        row = {"group": group, "method": method, "label": label, "n_seeds": len(df)}
        for k in METRICS:
            row[f"{k}_mean"] = df[k].mean()
            row[f"{k}_std"] = df[k].std(ddof=1) if len(df) > 1 else np.nan
        return row

    def ex006(method, seed):
        d = pd.read_csv(EX006_OUT / method / str(seed) / "sweep.csv").query("ber == 0")
        return {k: d[k].mean() for k in METRICS}

    rows = [stats([ex006("vpcae", 0)], "report_021", "vpcae", "VP-CAE\nTheis AE,\n1M upd."),
            stats([ex006("binary_cae", s) for s in SEEDS if (EX006_OUT / "binary_cae" / str(s) / "sweep.csv").exists()],
                  "report_021", "binary_cae", "Binary CAE\nex001 impl.,\n~2.5k upd.")]
    vp = [load_summary("vpcae", 128, s) for s in SEEDS]
    rows.append(stats([v for v in vp if v], "ex007", "vpcae", "VP-CAE\nTheis AE,\n1M upd."))
    final = [load_summary("binary_cae", 128, s) for s in SEEDS]
    final = [f for f in final if f]
    if final:
        rows.append(stats(final, "ex007", "binary_cae", "Binary CAE\nTheis arch.,\n1M upd."))
    else:
        interim = [json.load(open(p)) for s in SEEDS
                   if (p := result_path("binary_cae", 128, s) / "kodak_interim" / "summary.json").exists()]
        if interim:
            rows.append(stats(interim, "ex007", "binary_cae",
                              f"Binary CAE\nTheis arch., INTERIM\n{interim[0]['step'] // 1000}k of 1M upd."))
    return rows


def fig_metrics_bar_2bpp():
    """2 bpp の PSNR，SSIM，MS-SSIM を，report_021 の条件と ex007 の条件で棒グラフにする．"""
    rows = metric_values_2bpp()
    pd.DataFrame(rows).to_csv(FIG / "table_metrics_2bpp.csv", index=False)
    groups = [("report_021", "report_021 (ex006)"), ("ex007", "ex007 (same arch. & training)")]
    fig, axes = plt.subplots(1, 3, figsize=(19.2, 6.4))
    for ax, (k, name) in zip(axes, METRICS.items()):
        ticks, labels = [], []
        for gi, (g, gname) in enumerate(groups):
            for mi, method in enumerate(STYLE):
                r = next((r for r in rows if r["group"] == g and r["method"] == method), None)
                if r is None:
                    continue
                x = gi * 3.0 + mi * 1.15
                std = 0.0 if np.isnan(r[f"{k}_std"]) else r[f"{k}_std"]
                interim = "INTERIM" in r["label"]
                ax.bar(x, r[f"{k}_mean"], 0.8, yerr=std if std else None, color=STYLE[method][1],
                       hatch="//" if interim else None, edgecolor="white", capsize=4)
                fmt = "{:.2f}" if k == "psnr" else "{:.3f}"
                ax.text(x, r[f"{k}_mean"] + std, fmt.format(r[f"{k}_mean"]), ha="center", va="bottom", fontsize=10)
                ticks.append(x)
                labels.append(f"{r['label']}\n{r['n_seeds']} seed")
            ax.text(gi * 3.0 + 0.575, -0.25, gname, transform=ax.get_xaxis_transform(), ha="center", va="top",
                    fontsize=11, fontweight="bold")
        ax.set_xticks(ticks, labels, fontsize=8)
        ax.set_ylabel(name)
        ax.set_ylim(0, 40 if k == "psnr" else 1.05)
        ax.set_title(name.split(" ")[0])
        ax.grid(axis="y", alpha=0.3)
    handles = [plt.Rectangle((0, 0), 1, 1, color=STYLE["vpcae"][1]), plt.Rectangle((0, 0), 1, 1, color=STYLE["binary_cae"][1]),
               plt.Rectangle((0, 0), 1, 1, facecolor=STYLE["binary_cae"][1], hatch="//", edgecolor="white")]
    axes[0].legend(handles, ["VP-CAE", "Binary CAE", "Binary CAE (interim, training in progress)"], loc="upper left",
                   fontsize=9)
    fig.suptitle("Kodak24, 2 bpp, no bit errors (bar: mean over seeds, error bar: std over seeds)")
    save(fig, "fig_metrics_bar_2bpp")


def dot_plot(vp_df, bc, note, title_prefix, stem, bc_std=None, vp_note=None):
    """画像ごとの PSNR を VP-CAE と二値 CAE で比べるドットプロットを描く．

    Args:
        vp_df (pd.DataFrame): 画像名 × seed の VP-CAE の PSNR．
        bc (pd.Series): 画像名 → 二値 CAE の PSNR（seed の平均）．
        note (str): 二値 CAE の凡例の説明．
        title_prefix (str): 題名の先頭に付ける文字列．
        stem (str): 保存名．
        bc_std (pd.Series | None): 二値 CAE の seed 間の標準偏差．
        vp_note (str | None): VP-CAE の凡例の説明（None なら seed 数と mean ± std）．
    Returns:
        None
    """
    vp_mean = vp_df.mean(axis=1)
    vp_std = vp_df.std(axis=1, ddof=1) if vp_df.shape[1] > 1 else None
    vp_label = vp_note or f"{vp_df.shape[1]} seed, mean ± std"
    names = list(vp_mean.index)
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(6.4, 6.4))
    ax.hlines(y, vp_mean[names], bc[names], color="#bbbbbb", lw=1.5, zorder=1)
    ax.errorbar(vp_mean[names], y, xerr=None if vp_std is None else vp_std[names], fmt=STYLE["vpcae"][2],
                color=STYLE["vpcae"][1], ms=7, capsize=2, zorder=2,
                label=f"VP-CAE ({vp_label}): mean {vp_mean.mean():.2f} dB")
    ax.errorbar(bc[names], y, xerr=None if bc_std is None else bc_std[names], fmt=STYLE["binary_cae"][2],
                color=STYLE["binary_cae"][1], ms=8, capsize=2, zorder=3,
                label=f"Binary CAE ({note}): mean {bc.mean():.2f} dB")
    ax.set_yticks(y, [n.replace("kodim", "") for n in names], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(min(vp_mean.min(), bc.min()) - 1, max(vp_mean.max(), bc.max()) + 1)
    ax.set_xlabel("PSNR [dB]")
    ax.set_ylabel("Kodak image (kodimXX)")
    diff = (bc[names] - vp_mean[names]).mean()
    ax.set_title(f"{title_prefix}2 bpp, no bit errors: binary - VP = {diff:+.2f} dB (mean)",
                 fontsize=11 if title_prefix else 12)
    ax.grid(axis="x", alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), fontsize=9)
    save(fig, stem)


def main():
    """全ての図と表を作る（--rd6 では 6 点の図と表を figures/rd6/ に作る）．"""
    global BITS, FIG
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rd6", action="store_true", help="0.75，1.5 bpp を加えた 6 点の図と表を figures/rd6/ に作る")
    rd6 = p.parse_args().rd6
    if rd6:
        BITS, FIG = BITS_RD6, FIG / "rd6"
    FIG.mkdir(parents=True, exist_ok=True)
    per_seed = per_seed_table()
    per_seed.to_csv(FIG / "table_per_seed.csv", index=False)
    rd = rd_table(per_seed)
    rd.to_csv(FIG / "table_rd.csv", index=False)
    print(rd.to_string(index=False))
    fig_learning_curves()
    fig_learning_curves_loss()
    for metric in METRICS if not rd6 else []:  # 6 点の曲線は programs/slides/make_ex007_rd6_figures.py で作る
        fig_rd(rd, metric)
    fig_per_image_psnr()
    if not rd6:
        fig_psnr_2bpp()
        fig_psnr_2bpp_report021()
        fig_metrics_bar_2bpp()
    for sel in json.load(open(EX003_OUT / "figures" / "figure5_selection.json")):
        fig_recon(sel, full=False)
        fig_recon(sel, full=True)


if __name__ == "__main__":
    main()
