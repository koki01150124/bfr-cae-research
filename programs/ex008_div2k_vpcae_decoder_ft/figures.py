"""order_030：Decoder の追加学習の前後の VP-CAE と二値 CAE の比較の図と表（2 bpp，seed 0，Kodak24，ビット反転なし）．

入力（読み込むだけ）: ex008 の log.json と kodak_{before,final}/，ex007 の二値 CAE（C = 128）の log.json と kodak/
出力（outputs/ex008_div2k_vpcae_decoder_ft/figures/）:
    table_summary.csv     : 手法ごとの PSNR，SSIM，MS-SSIM の平均と，二値 CAE（seed 0）を上回った画像の枚数
    table_per_image.csv   : 画像ごとの PSNR
    fig_learning_curve    : 追加学習の検証 PSNR の推移（破線は二値 CAE の seed 0 の最後と最高の値）
    fig_per_image_psnr    : 画像ごとの PSNR（追加学習の前，後，二値 CAE）
    fig_recon_{画像名}    : 復元画像の拡大（ex003 の Figure 5 と同じ 3 枚，同じ位置）
図のラベルは英語．

実行例:
    .venv_pytorch/bin/python programs/ex008_div2k_vpcae_decoder_ft/figures.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "ex008_div2k_vpcae_decoder_ft"
FIG = OUT / "figures"
RUN = OUT / "decoder_ft" / "Dt128_lr0.0001_bs32" / "0"
BINARY = ROOT / "outputs" / "ex007_div2k_theis_binary_cae" / "binary_cae" / "C128_lr0.0001_bs32"
SELECTION = ROOT / "outputs" / "ex003_kodak_vpcae_theis" / "figures" / "figure5_selection.json"
KODAK = ROOT / "datasets" / "raw" / "kodak"
CROP = 128
METRICS = ["psnr", "ssim", "msssim"]
METHODS = {  # 名前: (Kodak24 の結果，凡例，色，印)
    "binary": (BINARY / "0" / "kodak", "Binary CAE", "#257de0", "^"),
    "before": (RUN / "kodak_before", "VP-CAE (before)", "#9ad6c2", "o"),
    "after": (RUN / "kodak_final", "VP-CAE (decoder fine-tuned)", "#009E73", "o"),
}
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, stem):
    """PNG と PDF で保存する．

    Args:
        fig (matplotlib.figure.Figure): 図．
        stem (str): 保存名（拡張子なし）．
    Returns:
        None
    """
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{stem}.{ext}", dpi=200)
    plt.close(fig)


def load_tables():
    """画像ごとの指標を読み，表を保存する．

    Returns:
        dict[str, pd.DataFrame]: 手法 → 画像名を行とする psnr，ssim，msssim．
    """
    dfs = {k: pd.read_csv(d / "per_image.csv").set_index("image")[METRICS] for k, (d, *_) in METHODS.items()}
    rows = [{"method": k, **df.mean().to_dict(),
             **{f"wins_vs_binary_{m}": int((df[m] > dfs["binary"][m]).sum()) for m in METRICS}} for k, df in dfs.items()]
    pd.DataFrame(rows).to_csv(FIG / "table_summary.csv", index=False)
    per = pd.DataFrame({k: df["psnr"] for k, df in dfs.items()})
    per["after_minus_before"] = per.after - per.before
    per["after_minus_binary"] = per.after - per.binary
    per.to_csv(FIG / "table_per_image.csv")
    print(pd.DataFrame(rows).round(4).to_string(), per.round(2).to_string(), per.describe().round(3).to_string(), sep="\n")
    return dfs


def fig_learning_curve():
    """追加学習の学習・検証 PSNR の推移を描く．"""
    log = json.load(open(RUN / "log.json"))
    fin = json.load(open(BINARY / "0" / "finished.json"))
    fig, ax = plt.subplots(figsize=(6.4, 6.4))
    x = np.array(log["step"]) / 1e3
    ax.plot(x, log["val_psnr"], "-o", ms=4, color=METHODS["after"][2], label="VP-CAE, validation")
    ax.plot(x, log["train_psnr"], "--", color=METHODS["after"][2], label="VP-CAE, training")
    ax.axhline(fin["final_val_psnr"], color=METHODS["binary"][2], ls="--", label="Binary CAE, validation (final)")
    ax.axhline(fin["best_val_psnr"], color=METHODS["binary"][2], ls=":", label="Binary CAE, validation (best)")
    ax.set_xlabel("Decoder fine-tuning updates [$10^3$]")
    ax.set_ylabel("PSNR [dB] (DIV2K patches)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    save(fig, "fig_learning_curve")


def fig_per_image(dfs):
    """画像ごとの PSNR をドットプロットで比べる．

    Args:
        dfs (dict[str, pd.DataFrame]): load_tables の戻り値．
    Returns:
        None
    """
    names = list(dfs["binary"].index)
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(6.4, 6.4))
    ax.hlines(y, dfs["before"].psnr, dfs["after"].psnr, color="#bbbbbb", lw=1.5, zorder=1)
    for k, (_, label, color, marker) in METHODS.items():
        ax.plot(dfs[k].psnr, y, marker, color=color, ms=7, label=f"{label}: mean {dfs[k].psnr.mean():.2f} dB")
    ax.set_yticks(y, [n.replace("kodim", "") for n in names], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("PSNR [dB]")
    ax.set_ylabel("Kodak image (kodimXX)")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=9, frameon=False)
    save(fig, "fig_per_image_psnr")


def fig_recon(sel, dfs):
    """原画像と 3 手法の復元画像の拡大を並べる．

    Args:
        sel (dict): figure5_selection.json の 1 要素（image，crop_top_left）．
        dfs (dict[str, pd.DataFrame]): load_tables の戻り値．
    Returns:
        None
    """
    name, (top, left) = sel["image"], sel["crop_top_left"]
    items = [(KODAK / f"{name}.png", f"Original ({name})")]
    items += [(METHODS[k][0] / "recon" / f"{name}.png", f"{METHODS[k][1]}\n{dfs[k].psnr[name]:.2f} dB")
              for k in ("binary", "before", "after")]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.8))
    for ax, (path, title) in zip(axes, items):
        ax.imshow(np.asarray(Image.open(path).convert("RGB"))[top:top + CROP, left:left + CROP], interpolation="nearest")
        ax.set_title(title, fontsize=11)
        ax.set_xticks([]), ax.set_yticks([])
    save(fig, f"fig_recon_{name}")


def main():
    """全ての図と表を作る．"""
    FIG.mkdir(parents=True, exist_ok=True)
    dfs = load_tables()
    fig_learning_curve()
    fig_per_image(dfs)
    for sel in json.load(open(SELECTION)):
        fig_recon(sel, dfs)


if __name__ == "__main__":
    main()
