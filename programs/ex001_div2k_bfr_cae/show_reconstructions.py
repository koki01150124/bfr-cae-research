"""代表的な Kodak 画像について，入力・BER=0・BER=p の復元画像を手法間で並べて保存する CLI．

反転マスクは evaluate.py と同じ (mask_seed, BER) の乱数生成器を，対象画像より前の画像の分も含めて同じ順序で消費して生成する．
そのため，表示する復元画像は eval_kodak_last.json の該当画像と同一のマスクによるものであり，PSNR が一致することを確認して記録する．

画像の選定基準（--select auto）:
    指定 seed の last モデルの評価結果から，画像ごとの PSNR 低下量 ΔPSNR_i = PSNR_i(BER=0) − PSNR_i(BER=p) を
    比較する全手法で平均し，その中央値に最も近い画像（典型例）と最大の画像（最悪例）を選ぶ．
    Kodak は学習後の評価にのみ使われており，この選定はモデル選択に影響しない．

実行例:
    python programs/ex001_div2k_bfr_cae/show_reconstructions.py \
        --run-dirs outputs/ex0011_div2k_bfr_cae_div2kval/cae/lc128_lr0.0001_ber0.1_bs32/0 \
                   outputs/ex0011_div2k_bfr_cae_div2kval/bfr_cae_fixed/lc128_lr0.0001_ber0.1_bs32/0 \
        --out-dir outputs/ex0011_div2k_bfr_cae_div2kval/figures/order003_bs32/reconstructions
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import KODAK_DIR, kodak_dataset  # noqa: E402
from evaluate import mask_generator  # noqa: E402
from model import CAE, DOWNSAMPLE, flip_bits, load_model, sample_flip_mask  # noqa: E402
from train import per_image_mse, psnr_from_mse  # noqa: E402


def select_images(evals, ber):
    """PSNR 低下量に基づき代表画像を選ぶ．

    Args:
        evals (list[dict]): 各手法の eval_kodak_last.json．
        ber (float): 比較する BER．
    Returns:
        dict[str, int]: {"typical": 中央値に最も近い画像の index, "worst": 最大の画像の index}，および各画像の低下量．
    """
    drops = []
    for ev in evals:
        r0 = next(r for r in ev["results"] if r["ber"] == 0.0)["per_image"]
        rp = next(r for r in ev["results"] if math.isclose(r["ber"], ber))["per_image"]
        drops.append([a["psnr"] - b["psnr"] for a, b in zip(r0, rp)])
    mean_drop = np.mean(drops, axis=0)
    typical = int(np.argmin(np.abs(mean_drop - np.median(mean_drop))))
    return {"typical": typical, "worst": int(np.argmax(mean_drop)), "mean_drop": mean_drop.tolist()}


@torch.no_grad()
def reconstruct(model, dataset, index, ber, mask_seed):
    """evaluate.py と同一の反転マスクで 1 枚の画像を復元する．

    Args:
        model (CAE): 評価するモデル．
        dataset (Dataset): Kodak データセット．
        index (int): 対象画像の index．
        ber (float): ビット反転確率．
        mask_seed (int): evaluate.py と同じマスクの乱数シード．
    Returns:
        tuple[torch.Tensor, torch.Tensor]: 原画像 x (1,3,H,W)，復元画像 x_tilde (1,3,H,W)．
    """
    device = next(model.parameters()).device
    gen = mask_generator(device, mask_seed, ber)
    for i in range(index):  # 先行画像のマスク分だけ乱数を同じ順序で消費する
        _, h, w = dataset[i].shape
        if ber > 0:
            sample_flip_mask(torch.empty(1, model.latent_channels, math.ceil(h / DOWNSAMPLE),
                                         math.ceil(w / DOWNSAMPLE), device=device), ber, gen)
    x = dataset[index].unsqueeze(0).to(device)
    _, _, z_hat = model(x)
    z_tilde = flip_bits(z_hat, sample_flip_mask(z_hat, ber, gen)) if ber > 0 else z_hat
    return x, model.decode(z_tilde)


def to_image(x):
    """テンソル (1,3,H,W) を uint8 配列 (H,W,3) に変換する．"""
    return (x[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255 + 0.5).astype(np.uint8)


def main(argv=None):
    """代表画像の比較図と個別画像，選定記録を保存する．"""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dirs", nargs="+", required=True, help="比較する run ディレクトリ（手法ごとに 1 つ，同じ seed）")
    p.add_argument("--ber", type=float, default=0.1)
    p.add_argument("--images", nargs="*", type=int, help="表示する画像 index（省略時は自動選定）")
    p.add_argument("--kodak-dir", type=str, default=str(KODAK_DIR))
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--checkpoint-name", type=str, default="last_checkpoint.pth", help="run ディレクトリ内の重みファイル名")
    p.add_argument("--eval-name", type=str, default="eval_kodak_last.json", help="同じ重みの評価結果 JSON の名前")
    a = p.parse_args(argv)

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    runs = [Path(r) for r in a.run_dirs]
    evals = [json.load(open(r / a.eval_name)) for r in runs]
    assert all(Path(e["checkpoint"]["path"]).name == a.checkpoint_name for e in evals), "評価 JSON と重みが対応しない"
    mask_seed = evals[0]["mask_seed"]
    assert all(e["mask_seed"] == mask_seed for e in evals), "手法間で mask_seed が異なる"
    sel = select_images(evals, a.ber)
    indices = a.images if a.images else [sel["typical"], sel["worst"]]
    dataset = kodak_dataset(a.kodak_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = [load_model(CAE, r / a.checkpoint_name, latent_channels=e["latent_channels"]).to(device).eval()
              for r, e in zip(runs, evals)]

    epochs = [e["checkpoint"]["epoch"] for e in evals]
    record = {"ber": a.ber, "mask_seed": mask_seed, "runs": [str(r) for r in runs],
              "checkpoint_name": a.checkpoint_name, "eval_name": a.eval_name, "checkpoint_epochs": epochs,
              "selection": "指定" if a.images else
              "ΔPSNR = PSNR(BER=0) − PSNR(BER=p) を手法平均し，中央値に最も近い画像（typical）と最大の画像（worst）",
              "mean_psnr_drop_per_image": sel["mean_drop"], "images": []}
    cols = 1 + 2 * len(models)
    fig, axes = plt.subplots(len(indices), cols, figsize=(3.2 * cols, 2.9 * len(indices)), squeeze=False)
    for row, idx in enumerate(indices):
        name = dataset.files[idx].name
        entry = {"index": idx, "file": name, "panels": []}
        x = dataset[idx].unsqueeze(0)
        axes[row][0].imshow(to_image(x))
        axes[row][0].set_title(f"{name}\nInput", fontsize=8)
        Image.fromarray(to_image(x)).save(out / f"{Path(name).stem}_input.png")
        col = 1
        for model, ev in zip(models, evals):
            for ber in [0.0, a.ber]:
                xr, xt = reconstruct(model, dataset, idx, ber, mask_seed)
                psnr = psnr_from_mse(per_image_mse(xt, xr)).item()
                ref = next(r for r in ev["results"] if math.isclose(r["ber"], ber))["per_image"][idx]["psnr"]
                entry["panels"].append({"method": ev["method"], "ber": ber, "psnr": psnr, "psnr_eval_json": ref,
                                        "matches_eval": abs(psnr - ref) < 1e-4})
                axes[row][col].imshow(to_image(xt))
                axes[row][col].set_title(f"{ev['method']}  BER={ber:g}\nPSNR(X, X̃)={psnr:.2f} dB", fontsize=8)
                Image.fromarray(to_image(xt)).save(out / f"{Path(name).stem}_{ev['method']}_ber{ber:g}.png")
                col += 1
        record["images"].append(entry)
    for ax in axes.flat:
        ax.axis("off")
    seed = json.load(open(runs[0] / "config.json"))["seed"]
    fig.suptitle(f"Kodak reconstructions ({a.checkpoint_name}, epoch {epochs[0]}, seed {seed}, "
                 f"same flip masks across methods)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "reconstructions.png", dpi=150)
    with open(out / "selection.json", "w") as f:
        json.dump(record, f, indent=4, ensure_ascii=False)
    print(json.dumps({k: v for k, v in record.items() if k != "mean_psnr_drop_per_image"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
