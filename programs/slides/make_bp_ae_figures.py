"""order_014：order_013（BP-AE）の発表スライド用の図と数値を作る．

入力は outputs/ex002_div2k_ae_binary_pattern/ の評価結果（eval/*.json），パターンの学習結果（bp_ae/*/summary.json），
学習ログ（{ae,cae}/.../log.json），復元画像（recon/），代表画像の選定（figures/qualitative/representatives.json）である．
出力は outputs/ex002_div2k_ae_binary_pattern/figures/slides/ の PNG と，スライドに載せる数値をまとめた numbers.json である．

手法名（既定は BP-AE）と保存先は引数で変えられる（order_015 で VP-CAE に改称した図を作成）．PNG と PDF を保存する．

実行例:
    .venv_pytorch/bin/python programs/slides/make_bp_ae_figures.py
    .venv_pytorch/bin/python programs/slides/make_bp_ae_figures.py --method-name VP-CAE \
        --out-dir outputs/ex002_div2k_ae_binary_pattern/figures/order015_vpcae/ja --lambda-only-method
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "outputs" / "ex002_div2k_ae_binary_pattern"
OUT = EXP / "figures" / "slides"
VALID_DIR = ROOT / "datasets" / "raw" / "DIV2K_valid_HR"
FONT = ROOT / ".ai" / "pptx-render" / "programs" / "pptx_renderer" / "fonts" / "vendor" / "BIZUDGothic-Regular.ttf"
LPS = [0.0, 0.001, 0.01, 0.1]
METHOD = "BP-AE"  # 図に表示する手法名（main で引数から設定する）
CONDS = {}        # 条件名 -> 表示名（set_method で設定する）
LAMBDA_ONLY = False  # True なら fig_lambda に手法（評価画像）の線のみを描く
COLORS = {"ae": "#7f7f7f", "cae": "#d62728", "bp_main_lam0": "#2ca02c", "bp_main_v0.0156_lam0": "#ff7f0e"}
CROP_IMAGES = ["0844.png", "0839.png"]  # 代表画像（評価前に選定）のうち smooth と typical


def set_method(name, init_labels=False):
    """図に表示する手法名を設定する．

    Args:
        name (str): 手法名（例：BP-AE，VP-CAE）．
        init_labels (bool): True なら主条件・補助条件の表示名に V の初期値の倍率（×1/8，×2/128）を添える．
    """
    global METHOD, CONDS
    METHOD = name
    main, supp = ("主条件\n(×1/8)", "補助条件\n(×2/128)") if init_labels else ("主条件", "補助条件")
    CONDS = {"ae": "通常AE", "cae": "二値CAE", "bp_main_lam0": f"{name}\n{main}", "bp_main_v0.0156_lam0": f"{name}\n{supp}"}


def save(fig, stem):
    """図を PNG と PDF で保存する．"""
    fig.savefig(OUT / f"{stem}.png", dpi=200)
    fig.savefig(OUT / f"{stem}.pdf")
    plt.close(fig)


def setup_font():
    """図の日本語フォントを BIZ UDGothic に設定する．"""
    font_manager.fontManager.addfont(str(FONT))
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(FONT)).get_name()
    plt.rcParams["font.size"] = 18
    plt.rcParams["axes.unicode_minus"] = False


def load_eval(name):
    """評価結果を画像名を索引とする表で返す．"""
    return pd.DataFrame(json.load(open(EXP / "eval" / f"{name}.json"))["images"]).set_index("image")


def load_summary(tag, lp):
    """パターンの学習の要約を返す．"""
    return json.load(open(EXP / "bp_ae" / tag / f"lam{lp:g}" / "summary.json"))


def fig_lambda(ev, numbers):
    """λ' とスパース率，λ' と PSNR の 2 枚組の図を作る．"""
    x = np.arange(len(LPS))
    sp_val = [ev[f"bp_main_lam{lp:g}"]["sparsity"].mean() for lp in LPS]
    sp_train = [1 - load_summary("main", lp)["train"]["ones_ratio"] for lp in LPS]
    psnr = [ev[f"bp_main_lam{lp:g}"]["psnr"].mean() for lp in LPS]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    ax = axes[0]
    if LAMBDA_ONLY:
        ax.plot(x, sp_val, "o-", color="#2ca02c", lw=2.5, ms=9, label=METHOD)
    else:
        ax.plot(x, sp_val, "o-", color="#2ca02c", lw=2.5, ms=9, label=f"{METHOD}（評価画像）")
        ax.plot(x, sp_train, "s--", color="#1f77b4", lw=2, ms=8, label=f"{METHOD}（学習特徴量）")
        ax.axhline(ev["cae"]["sparsity"].mean(), color=COLORS["cae"], ls=":", lw=2.5, label="二値CAE")
    ax.set_ylabel("スパース率（0の割合）")
    ax.set_ylim(0.35, 1.02)
    ax = axes[1]
    if LAMBDA_ONLY:
        ax.plot(x, psnr, "o-", color="#2ca02c", lw=2.5, ms=9, label=METHOD)
    else:
        ax.plot(x, psnr, "o-", color="#2ca02c", lw=2.5, ms=9, label=f"{METHOD}（主条件）")
        ax.axhline(ev["ae"]["psnr"].mean(), color=COLORS["ae"], ls="--", lw=2.5, label="通常AE")
        ax.axhline(ev["cae"]["psnr"].mean(), color=COLORS["cae"], ls=":", lw=2.5, label="二値CAE")
    ax.set_ylabel("PSNR [dB]")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels([f"{lp:g}" for lp in LPS])
        ax.set_xlabel("λ'（λ = λ' s）")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=14, loc="lower left" if ax is axes[1] else "center right")
    fig.tight_layout()
    save(fig, "fig_lambda")
    numbers["lambda"] = {f"{lp:g}": {"sparsity_valid": s, "sparsity_train": t, "psnr": p}
                         for lp, s, t, p in zip(LPS, sp_val, sp_train, psnr)}


def fig_methods(ev, numbers):
    """手法ごとの PSNR と，二値 CAE との画像ごとの PSNR の差の 2 枚組の図を作る．"""
    keys = list(CONDS)
    means = [ev[k]["psnr"].mean() for k in keys]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    bars = ax.bar(range(len(keys)), means, color=[COLORS[k] for k in keys], width=0.65)
    for b, m in zip(bars, means):
        ax.text(b.get_x() + b.get_width() / 2, m + 0.08, f"{m:.2f}", ha="center", va="bottom", fontsize=17)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([CONDS[k] for k in keys], fontsize=15)
    ax.set_ylim(22, 26.6)
    ax.set_ylabel("PSNR [dB]（100枚の平均）")
    ax.set_title("縦軸は 22 dB から表示", fontsize=13, loc="right")
    ax.grid(alpha=0.3, axis="y")
    ax = axes[1]
    rng = np.random.default_rng(0)
    for i, k in enumerate(["bp_main_lam0", "bp_main_v0.0156_lam0"]):
        d = (ev[k]["psnr"] - ev["cae"]["psnr"]).values
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(d)), d, s=16, alpha=0.6, color=COLORS[k])
        ax.plot([i - 0.28, i + 0.28], [d.mean()] * 2, color="k", lw=2.5)
        ax.text(i + 0.31, d.mean(), f"{d.mean():+.2f}", va="center", fontsize=16)
        numbers.setdefault("paired", {})[k] = {"mean": float(d.mean()), "wins": int((d > 0).sum()),
                                               "min": float(d.min()), "max": float(d.max())}
    ax.axhline(0, color=COLORS["cae"], ls=":", lw=2.5)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([CONDS["bp_main_lam0"], CONDS["bp_main_v0.0156_lam0"]], fontsize=15)
    ax.set_xlim(-0.5, 1.75)
    ax.set_ylabel("二値CAEとのPSNRの差 [dB]")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    save(fig, "fig_methods")
    numbers["methods"] = {k: {m: float(ev[k][m].mean()) for m in ["psnr", "ssim", "ms_ssim"]} for k in keys}


def crops(numbers):
    """代表画像の拡大領域を条件ごとに切り出して保存する．"""
    reps = {r["image"]: r for r in json.load(open(EXP / "figures" / "qualitative" / "representatives.json"))["selected"]}
    for name in CROP_IMAGES:
        r = reps[name]
        t, l, s = r["top"], r["left"], r["size"]
        srcs = {"original": VALID_DIR / name, **{k: EXP / "recon" / k / name for k in CONDS}}
        for k, path in srcs.items():
            Image.open(path).convert("RGB").crop((l, t, l + s, t + s)).save(OUT / f"crop_{name[:-4]}_{k}.png")
        full = Image.open(VALID_DIR / name).convert("RGB")
        full.thumbnail((640, 640))
        full.save(OUT / f"thumb_{name[:-4]}.png")
        numbers.setdefault("crops", {})[name] = {"criterion": r["criterion"], "top": t, "left": l, "size": s,
                                                 "width": Image.open(VALID_DIR / name).size[0],
                                                 "height": Image.open(VALID_DIR / name).size[1]}


def fig_curves(numbers):
    """通常 AE と二値 CAE の検証 PSNR の学習曲線を作る（付録）．"""
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    for k, lab in [("ae", "通常AE"), ("cae", "二値CAE")]:
        log = json.load(open(EXP / k / "lr0.0001_bs32" / "0" / "log.json"))
        ax.plot(log["epoch"], log["val_psnr"], color=COLORS[k], lw=2.5, label=lab)
        numbers.setdefault("curves", {})[k] = {"val_psnr_last": log["val_psnr"][-1], "lr_last": log["lr"][-1]}
    ax.set_xlabel("エポック")
    ax.set_ylabel("検証PSNR [dB]")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    save(fig, "fig_curves")


def main():
    """スライド用の図と数値を作る．"""
    global OUT, LAMBDA_ONLY
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method-name", default="BP-AE")
    p.add_argument("--out-dir", default=str(OUT))
    p.add_argument("--lambda-only-method", action="store_true",
                   help="fig_lambda に手法（評価画像）の線のみを描き，比較手法と学習特徴量の線を省く")
    p.add_argument("--init-labels", action="store_true", help="条件名に V の初期値の倍率（×1/8，×2/128）を添える")
    args = p.parse_args()
    LAMBDA_ONLY = args.lambda_only_method
    set_method(args.method_name, args.init_labels)
    OUT = Path(args.out_dir) if Path(args.out_dir).is_absolute() else ROOT / args.out_dir
    OUT.mkdir(parents=True, exist_ok=True)
    setup_font()
    names = ["ae", "cae", "bp_main_v0.0156_lam0"] + [f"bp_main_lam{lp:g}" for lp in LPS]
    ev = {n: load_eval(n) for n in names}
    numbers = {}
    fig_lambda(ev, numbers)
    fig_methods(ev, numbers)
    crops(numbers)
    fig_curves(numbers)
    for k in names:
        numbers.setdefault("eval", {})[k] = {m: float(ev[k][m].mean()) for m in ["psnr", "ssim", "ms_ssim"]}
        if "patterns_per_position" in ev[k]:
            numbers["eval"][k]["patterns_per_position"] = float(ev[k]["patterns_per_position"].mean())
            numbers["eval"][k]["time_bcd"] = float(ev[k]["time_bcd"].mean())
        numbers["eval"][k]["per_image_psnr"] = {img: float(v) for img, v in ev[k]["psnr"].items() if img in CROP_IMAGES}
    json.dump(numbers, open(OUT / "numbers.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: numbers[k] for k in ["methods", "paired", "lambda"]}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
