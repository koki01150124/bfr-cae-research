"""order_020：ex0032（表し方の工夫）と ex005（ノイズを加えた AE）の図と表．

出力（outputs/ex005_div2k_ae_noise/figures/）:
    table_all.csv                : 全条件の Kodak24 の PSNR，SSIM，MS-SSIM，相対誤差，検証パッチの PSNR
    fig_rd_psnr.{png,pdf}        : 横軸 bpp，縦軸 PSNR．CAE，JPEG（再現実装），Toderici et al.（論文，固定長）の曲線に各条件の点
    fig_rd_ssim.{png,pdf}        : 同じく SSIM（Toderici の SSIM は論文の Figure 4 に無いため描かない）
    fig_ex005_curves.{png,pdf}   : ex005 の検証 PSNR（ノイズあり，なし）と ‖z‖ の推移
    fig_recon.{png,pdf}          : report_018 と同じ 3 枚，同じ拡大位置の復元画像（2 bpp）

実行例（プロジェクトのルートから）:
    .venv_pytorch/bin/python programs/ex005_div2k_ae_noise/figures.py
"""

import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.append(str(Path(__file__).resolve().parents[1] / "ex0032_kodak_vpcae_structure"))
from ext import PROJECT_ROOT  # noqa: E402
from train import OUTPUT_ROOT, SEARCH_SPACE, run_dir  # noqa: E402

EX0032 = PROJECT_ROOT / "outputs" / "ex0032_kodak_vpcae_structure"
EX003 = PROJECT_ROOT / "outputs" / "ex003_kodak_vpcae_theis"
KODAK = PROJECT_ROOT / "datasets" / "raw" / "kodak"
CURVES = Path("/home/user/workspace/theis-cae/outputs/ex001_kodak_cae/figures/curves.csv")  # 読み取りのみ
FIG = OUTPUT_ROOT / "figures"
EX0032_CONDS = ["single", "sq", "multistage_S2", "multistage_S4", "split_G4", "split_G4_S2"]
LABELS = {"single": "VP single", "sq": "Scalar quant.", "multistage_S2": "VP 2-stage", "multistage_S4": "VP 4-stage",
          "split_G4": "VP split G4", "split_G4_S2": "VP split G4 + 2-stage"}
MARKERS = {"single": "o", "sq": "s", "multistage_S2": "^", "multistage_S4": "v", "split_G4": "D", "split_G4_S2": "P"}
BASE = [("CAE (ensemble) [ours]", "CAE", "#000000", "-"), ("JPEG (4:2:0, optimized) [ours]", "JPEG", "#ff0000", "-"),
        ("Toderici et al. (2016b) [paper]", "Toderici (fixed-length)", "#1f77b4", "--")]
CROP, SCALE = 128, 2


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


def row_from_summary(path, exp, cond, extra=None):
    """summary.json から表の 1 行を作る．

    Args:
        path (Path): summary.json．
        exp (str): 実験名．
        cond (str): 条件名．
        extra (dict | None): 加える列．
    Returns:
        dict: 表の 1 行．
    """
    s = json.load(open(path))
    k = s["kodak"]
    return {"exp": exp, "cond": cond, **(extra or {}), "bpp": k["bpp_mean"], "psnr": k["psnr_mean"],
            "ssim": k["ssim_mean"], "msssim": k["msssim_mean"], "kodak_rel_err": k["rel_err_mean"],
            "train_rel_err": s["train_rel_err"], "valid_psnr": s["valid_patch_psnr"], "dir": str(path.parent)}


def load_table():
    """ex0032 と ex005 の全条件の表を作る．

    Returns:
        pd.DataFrame: 表．
    """
    rows = []
    for bpp in (1, 2):
        for cond in EX0032_CONDS:
            p = EX0032 / cond / f"bpp{bpp}" / "0" / "summary.json"
            if p.exists():
                rows.append(row_from_summary(p, "ex0032 (ex003 AE)", cond))
    for d in sorted((OUTPUT_ROOT / "vpcae").glob("rho*_*")):
        rho, tag = d.name[3:].split("_")
        ae = json.load(open(d / "ae_only.json")) if (d / "ae_only.json").exists() else {}
        for cond in ("single", "multistage_S2"):
            p = d / cond / "bpp2" / "0" / "summary.json"
            if p.exists():
                rows.append(row_from_summary(p, f"ex005 rho={rho} {tag}", cond, {"ae_only_psnr": ae.get("psnr_mean")}))
    df = pd.DataFrame(rows)
    df.to_csv(FIG / "table_all.csv", index=False)
    return df


def fig_rd(df, metric, stem, ylabel, ylim):
    """横軸 bpp，縦軸 metric の図．

    Args:
        df (pd.DataFrame): 全条件の表．
        metric (str): "psnr" または "ssim"．
        stem (str): ファイル名．
        ylabel (str): 縦軸の名前．
        ylim (tuple[float, float]): 縦軸の範囲．
    """
    base = pd.read_csv(CURVES)
    fig, ax = plt.subplots(figsize=(5, 5))
    for curve, label, color, ls in BASE:
        c = base[(base.curve == curve) & (base.metric == metric)].sort_values("bpp")
        c = c[(c.bpp >= 0.5) & (c.bpp <= 2.5)]
        if len(c):
            ax.plot(c.bpp, c.value, ls, color=color, lw=1.8, label=label)
    for cond in EX0032_CONDS:
        d = df[(df.exp == "ex0032 (ex003 AE)") & (df.cond == cond)].sort_values("bpp")
        ax.plot(d.bpp, d[metric], "-" + MARKERS[cond], ms=6, lw=1, label=LABELS[cond])
    e5 = df[df.exp.str.startswith("ex005") & df.exp.str.endswith("best")]
    for _, r in e5.iterrows():
        ax.plot(r.bpp, r[metric], "*", ms=11, label=f"{r.exp.replace('ex005 ', 'noise AE ')} / {LABELS[r.cond]}")
    ax.set_xlabel("Bit rate [bpp]")
    ax.set_ylabel(ylabel)
    ax.set_xlim(0.45, 2.55)
    ax.set_ylim(*ylim)
    ax.grid(color="#dddddd", lw=0.6)
    ax.legend(fontsize=6, loc="lower right")
    save(fig, stem)


def fig_ex005_curves():
    """ex005 の検証 PSNR（ノイズあり，なし）と ‖z‖ の推移．"""
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for rho, color in zip(SEARCH_SPACE["rho"], ("#D55E00", "#0072B2")):
        h = pd.DataFrame(json.load(open(run_dir(rho, SEARCH_SPACE["lr"][0], SEARCH_SPACE["batch_size"][0], 0) / "log.json")))
        k = h.step / 1000
        axes[0].plot(k, h.val_psnr_noisy, "-o", color=color, label=f"rho={rho:g}, with noise")
        axes[0].plot(k, h.val_psnr_clean, "--s", color=color, alpha=0.6, label=f"rho={rho:g}, without noise")
        axes[1].plot(k, h.val_z_norm, "-o", color=color, label=f"rho={rho:g}")
    axes[0].set_ylabel("Validation PSNR [dB]")
    axes[1].set_ylabel("mean ||z|| (validation)")
    axes[1].set_yscale("log")
    for ax in axes:
        ax.set_xlabel("Updates [x1000]")
        ax.grid(color="#dddddd", lw=0.6)
        ax.legend(fontsize=8)
    save(fig, "fig_ex005_curves")


def fig_recon(df):
    """report_018 と同じ 3 枚，同じ拡大位置の復元画像（2 bpp）．

    Args:
        df (pd.DataFrame): 全条件の表．
    """
    selection = json.load(open(EX003 / "figures" / "figure5_selection.json"))
    pick = [("VP single", "ex0032 (ex003 AE)", "single"), ("Scalar quant.", "ex0032 (ex003 AE)", "sq"),
            ("VP 2-stage", "ex0032 (ex003 AE)", "multistage_S2")]
    e5 = df[df.exp.str.startswith("ex005") & (df.cond == "multistage_S2") & (df.bpp > 1.5)].sort_values("psnr")
    if len(e5):
        pick.append((f"Noise AE {e5.iloc[-1].exp[6:].split()[0]}, 2-stage", e5.iloc[-1].exp, "multistage_S2"))
    cols = [("Original", None)]
    for lab, exp, cond in pick:
        r = df[(df.exp == exp) & (df.cond == cond) & (df.bpp > 1.5)].iloc[0]
        cols.append((lab, Path(r["dir"]) / "kodak"))
    fig, axes = plt.subplots(len(selection), len(cols), figsize=(2.4 * len(cols), 2.6 * len(selection)))
    for i, sel in enumerate(selection):
        name, (top, left) = sel["image"], sel["crop_top_left"]
        for j, (lab, d) in enumerate(cols):
            path = KODAK / f"{name}.png" if d is None else d / "recon" / f"{name}.png"
            img = Image.open(path).convert("RGB").crop((left, top, left + CROP, top + CROP))
            ax = axes[i, j]
            ax.imshow(img.resize((CROP * SCALE, CROP * SCALE), Image.NEAREST))
            ax.set_xticks([])
            ax.set_yticks([])
            title = lab if d is None else f"{lab}\n{pd.read_csv(d / 'per_image.csv').set_index('image').psnr[name]:.2f} dB"
            ax.set_title(title, fontsize=8)
        axes[i, 0].set_ylabel(name, fontsize=9)
    save(fig, "fig_recon")


def main():
    """全ての図と表を作る．"""
    FIG.mkdir(parents=True, exist_ok=True)
    df = load_table()
    fig_rd(df, "psnr", "fig_rd_psnr", "PSNR [dB] (Kodak24)", (24, 41))
    fig_rd(df, "ssim", "fig_rd_ssim", "SSIM (Kodak24)", (0.55, 1.0))
    fig_ex005_curves()
    fig_recon(df)
    print(df[["exp", "cond", "bpp", "psnr", "ssim", "msssim", "kodak_rel_err", "train_rel_err", "valid_psnr"]
             + (["ae_only_psnr"] if "ae_only_psnr" in df else [])].to_string())
    print(f"[figures] {FIG}")


if __name__ == "__main__":
    main()
