"""order_016 の Step 5：Figure 4 形式のレート・歪み曲線，数値の表，Figure 5 形式の復元画像の比較．

レート・歪み曲線:
    VP-CAE は構造ごとに，seed ごとの Kodak24 の平均を求め，3 seed の平均を線，標準偏差を塗りつぶしで描く．
    比較手法の曲線は再現実装の figures/curves.csv（論文の図からの抽出値と，再現実装の計測値）を読み取りだけで用いる．
    figure4_vpcae_paper: 論文値の JPEG，JPEG 2000，Toderici et al.，CAE ＋ VP-CAE 2 本
    figure4_vpcae_ours : 計測した JPEG，JPEG 2000，CAE ＋ 論文値の Toderici et al. ＋ VP-CAE 2 本
    軸の範囲は論文と同じ．VP-CAE が範囲外になる場合は，範囲を広げた図（*_wide）も保存する．
数値の表（tables/）:
    0.25，0.5，1.0，1.5，2.0 bpp の PSNR，SSIM，MS-SSIM．比較手法は曲線の線形補間，VP-CAE は D̃ = 64 × bpp の点．
    VP-CAE の時間（Encoder，BCD，Decoder の Kodak24 の中央値）．
復元画像（figure5_vpcae_{画像名}）:
    seed 0 の結果を用いる．画像は 0.5 bpp の VP-CAE（Theis 構造）と CAE の PSNR の差で，差が平均に最も近い画像，
    最も小さい画像，最も大きい画像を選ぶ．CAE は 3 モデルの設定のうち VP-CAE の bpp を超えないもので MSE 最小の設定，
    JPEG と JPEG 2000 は VP-CAE の bpp を超えない最大の bpp に合わせる．拡大位置は 0.5 bpp での
    VP-CAE（Theis 構造）と CAE の二乗誤差の差が最大の 128×128 px（8 px 刻みで探索）．画像全体の図（*_full）も保存する．

実行例:
    .venv_pytorch/bin/python programs/ex003_kodak_vpcae_theis/figures.py
"""

import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from baselines_check import jp2_at, jpeg_at  # noqa: E402
from common import OUTPUT_ROOT, THEIS_OUT  # noqa: E402
from data import load_kodak  # noqa: E402

FIG_DIR = OUTPUT_ROOT / "figures"
METRICS = [("psnr", "PSNR [dB]", (20, 45)), ("ssim", "SSIM", (0.65, 1.0)), ("msssim", "MS-SSIM", (0.75, 1.0))]
TABLE_BPPS = [0.25, 0.5, 1.0, 1.5, 2.0]
FIG5_BPPS = [0.25, 0.375, 0.5, 1.0, 2.0]
SELECT_BPP = 0.5
CROP = 128
CAE_MODELS = ["0.01_96", "0.05_96", "0.2_64"]
VP_STYLE = {"3layer": ("VP-CAE (3-layer)", "#CC79A7"), "theis": ("VP-CAE (Theis arch.)", "#009E73")}
# 比較手法（再現実装 curves.csv の曲線名，凡例，色）
BASE = {
    "paper": [("JPEG (4:2:0, optimized) [paper]", "JPEG (4:2:0, optimized)", "#ff0000", "-"),
              ("JPEG 2000 [paper]", "JPEG 2000", "#e6b300", "-"),
              ("Toderici et al. (2016b) [paper]", "Toderici et al. (2016b)", "#6699ff", "-"),
              ("CAE (ensemble) [paper]", "CAE (ensemble)", "#000000", "-")],
    "ours": [("JPEG (4:2:0, optimized) [ours]", "JPEG (4:2:0, optimized)", "#ff0000", "-"),
             ("JPEG 2000 [ours]", "JPEG 2000", "#e6b300", "-"),
             ("Toderici et al. (2016b) [paper]", "Toderici et al. (2016b) [paper]", "#6699ff", "--"),
             ("CAE (ensemble) [ours]", "CAE (ensemble)", "#000000", "-")],
}
COLUMNS = [("original", "Original"), ("3layer", "VP-CAE (3-layer)"), ("theis", "VP-CAE (Theis arch.)"),
           ("cae", "CAE"), ("jp2", "JPEG 2000"), ("jpeg", "JPEG")]


def load_vpcae():
    """VP-CAE の Kodak24 の画像別の結果を全条件分読み込む．

    Returns:
        pd.DataFrame: 列 arch，dt，seed，image，bpp，psnr，ssim，msssim，time_*．
    """
    frames = []
    for path in sorted(OUTPUT_ROOT.glob("vpcae_*/Dt*/*/kodak/per_image.csv")):
        df = pd.read_csv(path)
        df["arch"] = path.parents[3].name.replace("vpcae_", "")
        df["dt"] = int(path.parents[2].name[2:])
        df["seed"] = int(path.parents[1].name)
        frames.append(df)
    if not frames:
        raise FileNotFoundError("VP-CAE の評価結果がない")
    return pd.concat(frames, ignore_index=True)


def vpcae_curves(df):
    """構造と D̃ ごとに，seed ごとの画像平均の，seed 間の平均と標準偏差を求める．

    Args:
        df (pd.DataFrame): load_vpcae の戻り値．
    Returns:
        pd.DataFrame: 列 arch，dt，bpp，n_seeds，{指標}_mean，{指標}_std．
    """
    per_seed = df.groupby(["arch", "dt", "seed"])[["bpp", "psnr", "ssim", "msssim"]].mean().reset_index()
    g = per_seed.groupby(["arch", "dt"])
    out = g[["bpp", "psnr", "ssim", "msssim"]].mean().add_suffix("_mean")
    out = out.join(g[["psnr", "ssim", "msssim"]].std(ddof=1).add_suffix("_std")).join(g.size().rename("n_seeds"))
    return out.reset_index().rename(columns={"bpp_mean": "bpp"})


def base_curves():
    """再現実装の曲線（論文値と計測値）を読み込む．

    Returns:
        pd.DataFrame: 列 curve，metric，bpp，value．
    """
    return pd.read_csv(THEIS_OUT / "figures" / "curves.csv")


def draw_figure4(vp, base, version, wide=False):
    """Figure 4 形式の図を描いて保存する．

    Args:
        vp (pd.DataFrame): vpcae_curves の戻り値．
        base (pd.DataFrame): base_curves の戻り値．
        version (str): "paper" または "ours"．
        wide (bool): 縦軸の範囲を VP-CAE が収まるよう広げるか．
    Returns:
        bool: VP-CAE が論文と同じ軸の範囲に収まっているか．
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
    inside = True
    for ax, (m, label, ylim) in zip(axes, METRICS):
        for curve, legend, color, ls in BASE[version]:
            c = base[(base.curve == curve) & (base.metric == m)].sort_values("bpp")
            ax.plot(c["bpp"], c["value"], ls, color=color, lw=1.5, label=legend)
        lo = ylim[0]
        for arch, (legend, color) in VP_STYLE.items():
            c = vp[vp.arch == arch].sort_values("bpp")
            if c.empty:
                continue
            mean, std = c[f"{m}_mean"], c[f"{m}_std"].fillna(0)
            ax.plot(c["bpp"], mean, "-o", color=color, lw=2, ms=3.5, label=legend)
            ax.fill_between(c["bpp"], mean - std, mean + std, color=color, alpha=0.25, lw=0)
            lo = min(lo, float((mean - std).min()))
        inside &= lo >= ylim[0]
        ax.set_xlim(0, 3)
        ax.set_ylim(np.floor(lo * 20) / 20 if (wide and m != "psnr") else (np.floor(lo) if wide else ylim[0]), ylim[1])
        ax.set_xlabel("Bit rate [bpp]")
        ax.set_ylabel(label)
        ax.grid(color="#dddddd", lw=0.6)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    name = f"figure4_vpcae_{version}" + ("_wide" if wide else "")
    for ext in ["png", "pdf"]:
        fig.savefig(FIG_DIR / f"{name}.{ext}", dpi=200)
    plt.close(fig)
    return inside


def tables(df, vp, base):
    """数値の表（指標と時間）を CSV で保存する．

    Args:
        df (pd.DataFrame): load_vpcae の戻り値．
        vp (pd.DataFrame): vpcae_curves の戻り値．
        base (pd.DataFrame): base_curves の戻り値．
    Returns:
        pd.DataFrame: 指標の表．
    """
    out = FIG_DIR / "tables"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for bpp in TABLE_BPPS:
        for curve in base.curve.unique():
            row = {"method": curve, "bpp": bpp}
            for m, _, _ in METRICS:
                c = base[(base.curve == curve) & (base.metric == m)].sort_values("bpp")
                row[m] = float(np.interp(bpp, c["bpp"], c["value"], left=np.nan, right=np.nan))
            rows.append(row)
        for arch, (legend, _) in VP_STYLE.items():
            c = vp[(vp.arch == arch) & np.isclose(vp.bpp, bpp)]
            if not c.empty:
                rows.append({"method": legend, "bpp": bpp, "n_seeds": int(c.n_seeds.iloc[0]),
                             **{m: float(c[f"{m}_mean"].iloc[0]) for m, _, _ in METRICS},
                             **{f"{m}_std": float(c[f"{m}_std"].iloc[0]) for m, _, _ in METRICS}})
    table = pd.DataFrame(rows)
    table.to_csv(out / "metrics_at_bpp.csv", index=False)
    timing = df.groupby(["arch", "dt", "seed"])[["time_encoder", "time_bcd", "time_decoder", "sweeps"]].median()
    timing.groupby(["arch", "dt"]).mean().to_csv(out / "timing_kodak_median.csv")
    vp.to_csv(out / "vpcae_curves.csv", index=False)
    return table


def cae_candidates():
    """再現 CAE の 3 モデルの全設定の画像別の結果を読み込む．

    Returns:
        pd.DataFrame: 列 model，setting，image，bpp，psnr，mse など．
    """
    df = pd.concat([pd.read_csv(THEIS_OUT / "CAE" / m / "0" / "kodak" / "per_image.csv") for m in CAE_MODELS],
                   ignore_index=True)
    df["mse"] = 255.0 ** 2 / 10 ** (df["psnr"] / 10)
    return df


def cae_at(cae, image, target_bpp):
    """CAE の設定のうち bpp が目標を超えないもので MSE が最小のものを選ぶ．

    Args:
        cae (pd.DataFrame): cae_candidates の戻り値．
        image (str): 画像名．
        target_bpp (float): 目標 bpp．
    Returns:
        dict | None: rec，bpp，psnr，setting（"{model}/{setting}"）．
    """
    c = cae[(cae.image == image) & (cae.bpp <= target_bpp)]
    if c.empty:
        return None
    r = c.loc[c.mse.idxmin()]
    path = THEIS_OUT / "CAE" / r["model"] / "0" / "kodak" / "reconstructions" / r["setting"] / f"{image}.png"
    return {"rec": np.asarray(Image.open(path).convert("RGB")), "bpp": float(r["bpp"]), "psnr": float(r["psnr"]),
            "setting": f"{r['model']}/{r['setting']}"}


def psnr(a, b):
    """PSNR [dB] を計算する．

    Args:
        a (np.ndarray): (H,W,3) uint8．
        b (np.ndarray): (H,W,3) uint8．
    Returns:
        float: PSNR．
    """
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float(10 * np.log10(255.0 ** 2 / max(mse, 1e-10)))


def select_images(df, cae):
    """復元画像の比較に用いる 3 枚を，0.5 bpp の VP-CAE（Theis 構造，seed 0）と CAE の PSNR の差で選ぶ．

    Args:
        df (pd.DataFrame): load_vpcae の戻り値．
        cae (pd.DataFrame): cae_candidates の戻り値．
    Returns:
        tuple[list[tuple[str, str]], pd.DataFrame]: [(画像名, 選んだ理由)]（平均に近い，最小，最大の順），画像ごとの差．
    """
    vp = df[(df.arch == "theis") & (df.seed == 0) & (df.dt == int(SELECT_BPP * 64))].set_index("image")["psnr"]
    diff = pd.Series({img: vp[img] - cae_at(cae, img, SELECT_BPP)["psnr"] for img in vp.index}, name="psnr_diff")
    order = [("mean", (diff - diff.mean()).abs().idxmin()), ("min", diff.idxmin()), ("max", diff.idxmax())]
    chosen, seen = [], set()
    for reason, img in order:
        if img in seen:  # 同じ画像が重なった場合は，次に条件に近い画像を選ぶ
            rest = diff.drop(list(seen))
            img = {"mean": (rest - diff.mean()).abs().idxmin(), "min": rest.idxmin(), "max": rest.idxmax()}[reason]
        seen.add(img)
        chosen.append((img, reason))
    return chosen, diff.to_frame()


def crop_position(orig, rec_a, rec_b):
    """2 つの復元画像の二乗誤差の差（a − b）が最大の CROP×CROP の位置を 8 px 刻みで探す．

    Args:
        orig (np.ndarray): 原画像 (H,W,3) uint8．
        rec_a (np.ndarray): VP-CAE（Theis 構造）の復元画像．
        rec_b (np.ndarray): CAE の復元画像．
    Returns:
        tuple[int, int]: 左上の (top, left)．
    """
    o = orig.astype(np.float64)
    d = ((rec_a - o) ** 2 - (rec_b - o) ** 2).sum(axis=2)
    ii = np.pad(d.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    best, pos = -np.inf, (0, 0)
    for top in range(0, d.shape[0] - CROP + 1, 8):
        for left in range(0, d.shape[1] - CROP + 1, 8):
            s = ii[top + CROP, left + CROP] - ii[top, left + CROP] - ii[top + CROP, left] + ii[top, left]
            if s > best:
                best, pos = s, (top, left)
    return pos


def vpcae_rec(arch, dt, image):
    """VP-CAE（seed 0）の復元画像を読み込む．

    Args:
        arch (str): 構造．
        dt (int): D̃．
        image (str): 画像名．
    Returns:
        np.ndarray: (H,W,3) uint8．
    """
    return np.asarray(Image.open(OUTPUT_ROOT / f"vpcae_{arch}" / f"Dt{dt}" / "0" / "kodak" / "recon" / f"{image}.png"))


def collect_row(orig, image, bpp, cae):
    """1 つのビットレートについて，各手法の復元画像と bpp，PSNR を集める．

    Args:
        orig (np.ndarray): 原画像．
        image (str): 画像名．
        bpp (float): VP-CAE のビットレート．
        cae (pd.DataFrame): cae_candidates の戻り値．
    Returns:
        dict[str, dict]: 列名 -> {rec, bpp, psnr, setting}．
    """
    row = {"original": {"rec": orig}}
    for arch in ("3layer", "theis"):
        rec = vpcae_rec(arch, int(round(bpp * 64)), image)
        row[arch] = {"rec": rec, "bpp": bpp, "psnr": psnr(orig, rec), "setting": f"Dt{int(round(bpp * 64))}"}
    row["cae"] = cae_at(cae, image, bpp)
    for key, fn in (("jp2", jp2_at), ("jpeg", jpeg_at)):
        r = fn(orig, bpp)
        row[key] = None if r is None else {**r, "psnr": psnr(orig, r["rec"])}
    return row


def draw_figure5(image, rows, crop, out_name):
    """復元画像の比較の図（行：ビットレート，列：手法）を描く．

    Args:
        image (str): 画像名．
        rows (list[dict]): collect_row の戻り値（FIG5_BPPS の順）．
        crop (tuple[int, int] | None): 拡大位置 (top, left)．None なら画像全体．
        out_name (str): 保存名（拡張子なし）．
    Returns:
        None
    """
    n_r, n_c = len(rows), len(COLUMNS)
    h, w = (CROP, CROP) if crop else rows[0]["original"]["rec"].shape[:2]
    cell = 2.4 if crop else 2.4 * w / h
    fig, axes = plt.subplots(n_r, n_c, figsize=(cell * n_c, 2.75 * n_r), squeeze=False)
    for r, (bpp, row) in enumerate(zip(FIG5_BPPS, rows)):
        for c, (key, title) in enumerate(COLUMNS):
            ax = axes[r][c]
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(title, fontsize=10)
            if c == 0:
                ax.set_ylabel(f"{bpp:g} bpp", fontsize=10)
            item = row.get(key)
            if (key == "original" and r > 0) or item is None:
                if item is None and key != "original":
                    ax.text(0.5, 0.5, "n/a", ha="center", va="center", transform=ax.transAxes)
                continue
            img = item["rec"][crop[0]:crop[0] + CROP, crop[1]:crop[1] + CROP] if crop else item["rec"]
            ax.imshow(img, interpolation="nearest")
            if key != "original":
                ax.set_xlabel(f"{item['bpp']:.3f} bpp / {item['psnr']:.2f} dB", fontsize=8)
    fig.suptitle(f"{image}" + (f" (crop {CROP}x{CROP} at top={crop[0]}, left={crop[1]})" if crop else ""), fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    for ext in ["png", "pdf"]:
        fig.savefig(FIG_DIR / f"{out_name}.{ext}", dpi=200)
    plt.close(fig)


def figure5(df):
    """復元画像の比較の図を作り，選んだ画像と各手法の設定を JSON で保存する．

    Args:
        df (pd.DataFrame): load_vpcae の戻り値．
    Returns:
        list[dict]: 画像ごとの記録．
    """
    cae = cae_candidates()
    chosen, diff = select_images(df, cae)
    diff.to_csv(FIG_DIR / "tables" / "fig5_psnr_diff_theis_minus_cae_0.5bpp.csv")
    kodak = dict(load_kodak())
    records = []
    for image, reason in chosen:
        orig = kodak[image]
        rows = [collect_row(orig, image, bpp, cae) for bpp in FIG5_BPPS]
        sel = rows[FIG5_BPPS.index(SELECT_BPP)]
        crop = crop_position(orig, sel["theis"]["rec"], sel["cae"]["rec"])
        draw_figure5(image, rows, crop, f"figure5_vpcae_{image}")
        draw_figure5(image, rows, None, f"figure5_vpcae_{image}_full")
        records.append({"image": image, "reason": reason, "psnr_diff_0.5bpp": float(diff.loc[image, "psnr_diff"]),
                        "crop_top_left": list(crop),
                        "settings": [{k: {kk: vv for kk, vv in v.items() if kk != "rec"} for k, v in row.items()
                                      if v is not None and k != "original"} for row in rows]})
    json.dump(records, open(FIG_DIR / "figure5_selection.json", "w"), indent=2)
    return records


def main():
    """全ての図と表を作る．"""
    (FIG_DIR / "tables").mkdir(parents=True, exist_ok=True)
    df, base = load_vpcae(), base_curves()
    vp = vpcae_curves(df)
    for version in ("paper", "ours"):
        if not draw_figure4(vp, base, version):
            draw_figure4(vp, base, version, wide=True)
    print(tables(df, vp, base).to_string())
    for r in figure5(df):
        print(r["image"], r["reason"], f"{r['psnr_diff_0.5bpp']:.2f} dB", r["crop_top_left"])


if __name__ == "__main__":
    main()
