"""order_013：復元画像による定性的評価（代表画像の事前選定と比較図の作成）．

代表画像の選定（select．評価結果を見る前に原画像の特徴量のみで決める）:
    輝度 Y = 0.299R + 0.587G + 0.114B，ラプラシアンの絶対値の平均を「細部の量」とする．
        texture : 細部の量が最大の画像（細かなテクスチャ）
        smooth  : 細部の量が最小の画像（平坦部・グラデーション）
        color   : 彩度の指標（Hasler & Süsstrunk の colorfulness）が最大の画像（色の再現）
        dark    : 平均輝度が最小の画像（暗部の階調）
        typical : 細部の量が中央値の画像（典型例）
    既に選んだ画像は除いて上から順に決める．
    拡大領域（256×256，32 画素刻み）は，texture / typical では細部の量，smooth / dark では輝度の標準偏差，
    color では色差成分の標準偏差が最大の位置とする．
比較図（figures）:
    side_by_side/{画像名}.png|pdf : 原画像，通常 AE，二値 CAE，BP-AE（表示条件 λ' = DISPLAY_LAMBDA）
    lambda_sweep/{画像名}.png|pdf : 原画像，BP-AE（全 λ'）
    zoom.png|pdf                   : 代表画像の同一領域の拡大（原画像上に赤枠で位置を示す．--extra で補助条件の列を追加）
    各パネルの PSNR，SSIM，bpp は画像全体の値である．
    全体図は全手法で同じ縮小率（長辺 DISPLAY_LONG 画素，双線形）で表示し，拡大図は等倍（最近傍）で表示する．

実行例:
    .venv_pytorch/bin/python programs/ex002_div2k_ae_binary_pattern/qualitative.py select
    .venv_pytorch/bin/python programs/ex002_div2k_ae_binary_pattern/qualitative.py figures --tag main
"""

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402
from tqdm import tqdm  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import list_valid, load_image  # noqa: E402
from patterns import LAMBDA_PRIMES  # noqa: E402
from train import OUTPUT_ROOT  # noqa: E402

CROP = 256
STRIDE = 32
DISPLAY_LAMBDA = 0.0
DISPLAY_LONG = 680
FIG_SUBDIR = Path("figures") / "qualitative"


def luminance(x):
    """RGB 画像 (3,H,W) の輝度 (H,W) を返す．"""
    return 0.299 * x[0] + 0.587 * x[1] + 0.114 * x[2]


def laplacian_abs(y):
    """輝度 (H,W) のラプラシアンの絶対値 (H-2,W-2) を返す．"""
    k = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=y.dtype).view(1, 1, 3, 3)
    return F.conv2d(y[None, None], k)[0, 0].abs()


def colorfulness(x):
    """Hasler & Süsstrunk の colorfulness（[0,1] の画像に対する値）を返す．"""
    rg, yb = x[0] - x[1], 0.5 * (x[0] + x[1]) - x[2]
    return (torch.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * torch.sqrt(rg.mean() ** 2 + yb.mean() ** 2)).item()


def best_window(score_map, size=CROP, stride=STRIDE, reduce="mean"):
    """score_map (H,W) 上で size×size の窓の平均（または標準偏差）が最大となる左上の位置を返す．

    Args:
        score_map (torch.Tensor): 形状 (H,W)．
        size (int): 窓の一辺．
        stride (int): 探索の刻み．
        reduce (str): "mean" または "std"．
    Returns:
        tuple[int, int]: (top, left)．
    """
    m = score_map[None, None]
    mean = F.avg_pool2d(m, size, stride)
    if reduce == "std":
        mean = (F.avg_pool2d(m ** 2, size, stride) - mean ** 2).clamp_min(0).sqrt()
    idx = int(mean.flatten().argmax())
    return (idx // mean.shape[-1]) * stride, (idx % mean.shape[-1]) * stride


def image_features(path):
    """選定に用いる原画像の特徴量を求める．"""
    x = load_image(path)
    y = luminance(x)
    lap = laplacian_abs(y)
    return {"image": path.name, "detail": lap.mean().item(), "colorfulness": colorfulness(x),
            "mean_luma": y.mean().item(), "x": x, "y": y, "lap": lap}


def select_representatives(out_path):
    """代表画像 5 枚と拡大領域を原画像の特徴量のみで選び，JSON に保存する．"""
    feats = [image_features(p) for p in tqdm(list_valid(), leave=False, desc="select")]
    order = {
        "texture": sorted(feats, key=lambda f: -f["detail"]),
        "smooth": sorted(feats, key=lambda f: f["detail"]),
        "color": sorted(feats, key=lambda f: -f["colorfulness"]),
        "dark": sorted(feats, key=lambda f: f["mean_luma"]),
        "typical": sorted(feats, key=lambda f: abs(f["detail"] - float(np.median([g["detail"] for g in feats])))),
    }
    chosen, used = [], set()
    for crit, ranked in order.items():
        f = next(g for g in ranked if g["image"] not in used)
        used.add(f["image"])
        if crit in ("texture", "typical"):
            top, left = best_window(F.pad(f["lap"], (1, 1, 1, 1)))
        elif crit == "color":
            x = f["x"]
            top, left = best_window(torch.sqrt((x[0] - x[1]) ** 2 + (0.5 * (x[0] + x[1]) - x[2]) ** 2), reduce="std")
        else:
            top, left = best_window(f["y"], reduce="std")
        chosen.append({"criterion": crit, "image": f["image"], "top": top, "left": left, "size": CROP,
                       "detail": f["detail"], "colorfulness": f["colorfulness"], "mean_luma": f["mean_luma"]})
    rule = ("輝度のラプラシアンの絶対値の平均（detail）が最大＝texture，最小＝smooth，colorfulness 最大＝color，"
            "平均輝度最小＝dark，detail が中央値に最も近い＝typical（既選択を除く）．拡大領域は 256×256（32 画素刻み）で，"
            "texture / typical は detail，smooth / dark は輝度の標準偏差，color は色差の標準偏差が最大の位置．")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"rule": rule, "selected": chosen}, open(out_path, "w"), indent=1, ensure_ascii=False)
    for c in chosen:
        print(f"[select] {c['criterion']:8s} {c['image']} (top {c['top']}, left {c['left']})")


def load_eval(root, name):
    """評価結果 JSON を画像名で引ける辞書として読み込む．"""
    data = json.load(open(Path(root) / "eval" / f"{name}.json"))
    return {r["image"]: r for r in data["images"]}


def label(name, rec, lam=None):
    """図の題目（条件名，PSNR，SSIM，bpp，BP-AE は λ' とスパース率）を作る．"""
    text = f"{name}\nPSNR {rec['psnr']:.2f} dB, SSIM {rec['ssim']:.3f}\n"
    text += "bpp: undefined" if rec.get("bpp") is None else f"bpp {rec['bpp']:.3f}"
    if lam is not None:
        text += f"\nλ'={lam:g}, sparsity {rec['sparsity']:.3f}"
    return text


def show_image(arr):
    """全体図の表示用に長辺 DISPLAY_LONG 画素へ縮小した配列を返す（全手法で同じ縮小率）．"""
    img = Image.fromarray(arr)
    scale = DISPLAY_LONG / max(img.size)
    return np.asarray(img.resize((round(img.size[0] * scale), round(img.size[1] * scale)), Image.BILINEAR))


def read_png(path):
    """PNG を uint8 の配列として読み込む．"""
    return np.asarray(Image.open(path).convert("RGB"))


def save_fig(fig, path):
    """図を PNG と PDF で保存する．"""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=110, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), dpi=110, bbox_inches="tight")
    plt.close(fig)


def panel_row(axes, panels):
    """1 行分のパネル（配列，題目）を描画する．"""
    for ax, (arr, title) in zip(axes, panels):
        ax.imshow(arr)
        ax.set_title(title, fontsize=8)
        ax.axis("off")


def make_figures(args):
    """全画像の横並びの比較図と代表画像の拡大図を作る．"""
    root, tag = Path(args.output_root), args.tag
    bp = {lp: f"bp_{tag}_lam{lp:g}" for lp in LAMBDA_PRIMES}
    ev = {"ae": load_eval(root, "ae"), "cae": load_eval(root, "cae"), **{lp: load_eval(root, n) for lp, n in bp.items()}}
    files = list_valid(args.limit)
    for path in tqdm(files, leave=False, desc="figures"):
        name, orig = path.name, read_png(path)
        rec = {k: v[name] for k, v in ev.items()}
        main = [(show_image(orig), f"original {name}"),
                (show_image(read_png(root / "recon" / "ae" / name)), label("AE", rec["ae"])),
                (show_image(read_png(root / "recon" / "cae" / name)), label("binary CAE", rec["cae"])),
                (show_image(read_png(root / "recon" / bp[DISPLAY_LAMBDA] / name)),
                 label("BP-AE", rec[DISPLAY_LAMBDA], DISPLAY_LAMBDA))]
        fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
        panel_row(axes, main)
        save_fig(fig, root / FIG_SUBDIR / "side_by_side" / name)
        sweep = [(show_image(orig), f"original {name}")] + [
            (show_image(read_png(root / "recon" / bp[lp] / name)), label("BP-AE", rec[lp], lp)) for lp in LAMBDA_PRIMES]
        fig, axes = plt.subplots(1, len(sweep), figsize=(4 * len(sweep), 4.4))
        panel_row(axes, sweep)
        save_fig(fig, root / FIG_SUBDIR / "lambda_sweep" / name)
    make_zoom(root, bp, ev, args.extra)


def make_zoom(root, bp, ev, extra=(), method="BP-AE", out_path=None):
    """代表画像の同一領域の拡大比較図を作る．

    Args:
        root (Path): 実験の出力ディレクトリ．
        bp (dict): λ' -> BP-AE の条件名．
        ev (dict): 条件 -> 画像ごとの評価結果．
        extra (Iterable[str]): 追加する列（"条件:表示名"）．
        method (str): 図に表示する手法名（order_015 で VP-CAE に改称）．
        out_path (Path | None): 保存先（拡張子なし）．None なら figures/qualitative/zoom．
    """
    reps = json.load(open(root / FIG_SUBDIR / "representatives.json"))["selected"]
    cols = [("AE", "ae", None), ("binary CAE", "cae", None)] + [(method, bp[lp], lp) for lp in LAMBDA_PRIMES]
    for item in extra:
        cond, title = item.split(":", 1)
        ev[cond] = load_eval(root, cond)
        cols.append((title, cond, json.load(open(Path(root) / "eval" / f"{cond}.json"))["lambda_prime"]))
    fig, axes = plt.subplots(len(reps), len(cols) + 2, figsize=(2.6 * (len(cols) + 2), 3.1 * len(reps)))
    for row, rep in zip(axes, reps):
        name, t, l, s = rep["image"], rep["top"], rep["left"], rep["size"]
        orig = read_png(Path(list_valid()[0]).parent / name)
        row[0].imshow(orig)
        row[0].add_patch(mpatches.Rectangle((l, t), s, s, fill=False, edgecolor="red", linewidth=1.5))
        row[0].set_title(f"{name} ({rep['criterion']})", fontsize=8)
        row[1].imshow(orig[t:t + s, l:l + s], interpolation="nearest")
        row[1].set_title("original (crop)", fontsize=8)
        for ax, (title, cond, lam) in zip(row[2:], cols):
            rec = ev[cond if cond in ev else lam][name]
            ax.imshow(read_png(root / "recon" / cond / name)[t:t + s, l:l + s], interpolation="nearest")
            ax.set_title(label(title, rec, lam), fontsize=7)
        for ax in row:
            ax.axis("off")
    save_fig(fig, out_path or root / FIG_SUBDIR / "zoom")


def main(argv=None):
    """select（代表画像の選定）または figures（比較図の作成）を実行する．"""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["select", "figures", "zoom"])
    p.add_argument("--tag", default="main")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--extra", nargs="*", default=[], help="拡大図に追加する BP-AE（評価名:表示名）")
    p.add_argument("--method-name", default="BP-AE", help="拡大図に表示する手法名")
    p.add_argument("--zoom-out", default=None, help="拡大図の保存先（拡張子なし．既定は figures/qualitative/zoom）")
    p.add_argument("--output-root", default=str(OUTPUT_ROOT))
    args = p.parse_args(argv)
    if args.command == "select":
        select_representatives(Path(args.output_root) / FIG_SUBDIR / "representatives.json")
    elif args.command == "zoom":
        root = Path(args.output_root)
        bp = {lp: f"bp_{args.tag}_lam{lp:g}" for lp in LAMBDA_PRIMES}
        ev = {"ae": load_eval(root, "ae"), "cae": load_eval(root, "cae"), **{lp: load_eval(root, n) for lp, n in bp.items()}}
        make_zoom(root, bp, ev, args.extra, args.method_name, Path(args.zoom_out) if args.zoom_out else None)
    else:
        make_figures(args)


if __name__ == "__main__":
    main()
