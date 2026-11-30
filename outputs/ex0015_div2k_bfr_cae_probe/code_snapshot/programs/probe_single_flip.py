"""P3（order_010）：二値潜在の 1 ビットのみを反転したときの画像への影響の分析（学習なし．C8，C6 の予備評価）．

各対象モデルについて，DIV2K Validation の 20 枚（100 枚から等間隔に選択，中央 512x512，潜在 128x64x64）で，
画像ごとに全 128 チャネルについて SAMPLES_PER_CHANNEL 個ずつ空間位置を一様に抽出し，1 ビットを反転する．
位置の抽出は乱数シード SAMPLE_SEED で行い，全モデルで同じ（画像，チャネル，位置）の組を用いる．
空間位置は，周囲 MARGIN ブロックの距離の集計が画像端で欠けないよう，端から MARGIN ブロック以上内側に限る．

反転 1 回ごとの記録（Δ = D(z_flip) - D(z_hat)，e = Σ_RGB Δ^2）:
    energy        : Σ e（誤差のエネルギー）
    frac_r{r}     : 反転位置のブロックから Chebyshev 距離 r ブロック以内（(2r+1)x(2r+1) ブロック，r = 0..MARGIN）の e の割合．
                    frac_r0 は対応する 8x8 領域内の割合で，1 - frac_r0 が 8x8 領域の外側に出る割合
    dmse / dpsnr  : 原画像に対する MSE / PSNR の変化（D(z_flip) と D(z_hat) の差）
    bit           : 反転前のビットの値
さらに，反転位置を中心に揃えた e の平均（(2*MARGIN+1)*8 画素四方）と，代表例の |Δ| の切り出しを保存する．

実行例:
    python programs/ex001_div2k_bfr_cae/probe_single_flip.py
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_common import OUT_ROOT, SEEDS, SOURCES, load_source_model, source_checkpoint, valid_dataset  # noqa: E402
from train import git_info  # noqa: E402

NUM_IMAGES = 20
CROP = 512
SAMPLES_PER_CHANNEL = 4
MARGIN = 4
SAMPLE_SEED = 0
BATCH = 16
BLOCK = 8


def sample_flips(num_images, channels, h, w, per_channel=SAMPLES_PER_CHANNEL, margin=MARGIN, seed=SAMPLE_SEED):
    """（画像，チャネル，行，列）の組を，チャネルごとに同数，位置は内側の領域から一様に抽出する．

    Args:
        num_images (int): 画像の枚数．
        channels (int): 潜在チャネル数．
        h (int): 潜在の高さ．
        w (int): 潜在の幅．
        per_channel (int): 1 画像・1 チャネルあたりの抽出数．
        margin (int): 端から除くブロック数．
        seed (int): 乱数シード．
    Returns:
        np.ndarray: 形状 (num_images * channels * per_channel, 4) の整数配列（image, channel, row, col）．
    """
    rng = np.random.default_rng(seed)
    n = channels * per_channel
    rows = []
    for k in range(num_images):
        ch = np.repeat(np.arange(channels), per_channel)
        r = rng.integers(margin, h - margin, n)
        c = rng.integers(margin, w - margin, n)
        rows.append(np.stack([np.full(n, k), ch, r, c], axis=1))
    return np.concatenate(rows)


def flip_stats(err, rows, cols, margin=MARGIN, block=BLOCK):
    """1 ビット反転による誤差マップから，エネルギーと距離ごとの割合，中心を揃えた切り出しを求める．

    Args:
        err (torch.Tensor): e = Σ_RGB Δ^2．形状 (B, H, W)．
        rows (np.ndarray): 反転位置の行（ブロック単位）．形状 (B,)．
        cols (np.ndarray): 反転位置の列（ブロック単位）．形状 (B,)．
        margin (int): 距離の集計の最大ブロック数．
        block (int): 1 ブロックの画素数（一辺）．
    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: energy (B,)，frac (B, margin+1)，中心を揃えた e (B, S, S)，
            S = (2*margin+1)*block．
    """
    energy = err.sum(dim=(1, 2))
    size = (2 * margin + 1) * block
    crops, fracs = [], []
    for b in range(err.shape[0]):
        top, left = (rows[b] - margin) * block, (cols[b] - margin) * block
        crop = err[b, top:top + size, left:left + size]
        crops.append(crop)
        f = []
        for r in range(margin + 1):
            lo, hi = (margin - r) * block, (margin + r + 1) * block
            f.append(crop[lo:hi, lo:hi].sum())
        fracs.append(torch.stack(f))
    fr = torch.stack(fracs) / energy.clamp_min(1e-30)[:, None]
    return energy.cpu().numpy(), fr.cpu().numpy(), torch.stack(crops).cpu().numpy()


@torch.no_grad()
def analyze_model(model, images, flips, device, batch=BATCH):
    """1 モデルについて全ての抽出位置で 1 ビット反転の影響を測る．

    Args:
        model (CAE): 学習済みモデル．
        images (list[torch.Tensor]): 画像 (3, H, W) のリスト．
        flips (np.ndarray): sample_flips の結果．
        device (str): デバイス．
        batch (int): 同時に復号する反転の数．
    Returns:
        dict[str, np.ndarray]: 反転ごとの記録と，中心を揃えた e の平均（mean_map，mean_map_normalized）．
    """
    rec = {k: [] for k in ("energy", "frac", "dmse", "dpsnr", "bit")}
    size = (2 * MARGIN + 1) * BLOCK
    sum_map, sum_norm = np.zeros((size, size)), np.zeros((size, size))
    for k, img in enumerate(tqdm(images, leave=False, desc="images")):
        x = img.unsqueeze(0).to(device)
        z_hat = (model.encoder(x) >= 0.5).float()
        base = model.decode(z_hat)
        mse0 = (base - x).pow(2).mean()
        sel = flips[flips[:, 0] == k]
        for s in range(0, len(sel), batch):
            part = sel[s:s + batch]
            z = z_hat.repeat(len(part), 1, 1, 1)
            idx = torch.arange(len(part), device=device)
            ch, r, c = (torch.as_tensor(part[:, j], device=device) for j in (1, 2, 3))
            rec["bit"].append(z[idx, ch, r, c].cpu().numpy())
            z[idx, ch, r, c] = 1 - z[idx, ch, r, c]
            out = model.decode(z)
            err = (out - base).pow(2).sum(dim=1)
            mse = (out - x).pow(2).mean(dim=(1, 2, 3))
            energy, frac, crops = flip_stats(err, part[:, 2], part[:, 3])
            rec["energy"].append(energy)
            rec["frac"].append(frac)
            rec["dmse"].append((mse - mse0).cpu().numpy())
            rec["dpsnr"].append((10 * torch.log10(mse0 / mse)).cpu().numpy())
            sum_map += crops.sum(axis=0)
            sum_norm += (crops / np.maximum(energy, 1e-30)[:, None, None]).sum(axis=0)
    out = {k: np.concatenate(v) for k, v in rec.items()}
    out["mean_map"], out["mean_map_normalized"] = sum_map / len(flips), sum_norm / len(flips)
    return out


@torch.no_grad()
def save_examples(model, image, flips, energy, device, path):
    """代表例（エネルギーの最大・中央・最小付近の反転）の |Δ| の切り出しを保存する（画像 0 のみ）．

    Args:
        model (CAE): 学習済みモデル．
        image (torch.Tensor): 画像 (3, H, W)．
        flips (np.ndarray): 画像 0 の反転の組．
        energy (np.ndarray): flips に対応するエネルギー．
        device (str): デバイス．
        path (Path): 保存先（npz）．
    Returns:
        None
    """
    x = image.unsqueeze(0).to(device)
    z_hat = (model.encoder(x) >= 0.5).float()
    base = model.decode(z_hat)
    order = np.argsort(energy)
    picks = order[[-1, -2, len(order) // 2, len(order) // 2 + 1, 1, 0]]
    size = (2 * MARGIN + 1) * BLOCK
    crops = []
    for p in picks:
        _, ch, r, c = flips[p]
        z = z_hat.clone()
        z[0, ch, r, c] = 1 - z[0, ch, r, c]
        d = (model.decode(z) - base).abs()[0]
        top, left = (r - MARGIN) * BLOCK, (c - MARGIN) * BLOCK
        crops.append(d[:, top:top + size, left:left + size].cpu().numpy())
    np.savez_compressed(path, crops=np.stack(crops), flips=flips[picks], energy=energy[picks])


def summarize(rec, channels):
    """反転ごとの記録を要約する．

    Args:
        rec (dict[str, np.ndarray]): analyze_model の結果．
        channels (np.ndarray): 各反転のチャネル．
    Returns:
        dict: 全体の分布の要約とチャネルごとの統計．
    """
    e, frac = rec["energy"], rec["frac"]
    nz = e > 0
    out_frac = 1 - frac[nz, 0]
    q = lambda v: {f"p{p}": float(np.percentile(v, p)) for p in (5, 25, 50, 75, 95)}  # noqa: E731
    per_ch = [{"channel": int(c), "energy_mean": float(e[channels == c].mean()),
               "energy_median": float(np.median(e[channels == c])),
               "out_of_block_mean": float(np.mean(1 - frac[(channels == c) & nz, 0])) if (nz & (channels == c)).any()
               else float("nan"),
               "dpsnr_mean": float(rec["dpsnr"][channels == c].mean())} for c in np.unique(channels)]
    ch_mean = np.array([r["energy_mean"] for r in per_ch])
    return {
        "num_flips": int(len(e)), "num_zero_effect": int((~nz).sum()),
        "energy": {"mean": float(e.mean()), **q(e)},
        "out_of_block_fraction": {"mean": float(out_frac.mean()), **q(out_frac),
                                  "energy_weighted": float(1 - (frac[nz, 0] * e[nz]).sum() / e[nz].sum())},
        "within_radius_fraction_mean": {f"r{r}": float(frac[nz, r].mean()) for r in range(frac.shape[1])},
        "beyond_margin_fraction_mean": float(1 - frac[nz, -1].mean()),
        "dpsnr": {"mean": float(rec["dpsnr"].mean()), **q(rec["dpsnr"]),
                  "fraction_improved": float((rec["dpsnr"] > 0).mean())},
        "bit_0_to_1_energy_mean": float(e[rec["bit"] == 0].mean()) if (rec["bit"] == 0).any() else float("nan"),
        "bit_1_to_0_energy_mean": float(e[rec["bit"] == 1].mean()) if (rec["bit"] == 1).any() else float("nan"),
        "channel_energy_cv": float(ch_mean.std() / ch_mean.mean()),
        "channel_energy_top10_share": float(np.sort(ch_mean)[::-1][: max(len(ch_mean) // 10, 1)].sum() / ch_mean.sum()),
        "per_channel": per_ch,
    }


def run(source, seed, device):
    """1 モデルについて P3 を実行し，結果を保存する．

    Args:
        source (str): 対象モデルのラベル．
        seed (int): seed．
        device (str): デバイス．
    Returns:
        Path: 結果ファイル．
    """
    out_dir = OUT_ROOT / "p3_single_flip" / source / str(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    model = load_source_model(source, seed, device)
    data = valid_dataset(crop=CROP)
    picks = np.linspace(0, len(data) - 1, NUM_IMAGES).round().astype(int)
    images = [data[i] for i in picks]
    h = w = CROP // BLOCK
    flips = sample_flips(NUM_IMAGES, model.latent_channels, h, w)
    rec = analyze_model(model, images, flips, device)
    np.savez_compressed(out_dir / "per_flip.npz", flips=flips, **{k: v for k, v in rec.items()})
    save_examples(model, images[0], flips[flips[:, 0] == 0], rec["energy"][flips[:, 0] == 0], device,
                  out_dir / "examples.npz")
    out = {"probe": "P3_single_flip", "source": source, "seed": seed, "checkpoint": str(source_checkpoint(source, seed)),
           "images": [data.files[i].name for i in picks], "crop": CROP, "samples_per_channel": SAMPLES_PER_CHANNEL,
           "margin_blocks": MARGIN, "sample_seed": SAMPLE_SEED, "time_sec": time.time() - t0, "git": git_info(),
           "summary": summarize(rec, flips[:, 1])}
    path = out_dir / "result.json"
    json.dump(out, open(path, "w"), indent=1, ensure_ascii=False)
    return path


def main(argv=None):
    """CLI：対象モデル x seed について P3 を実行する（結果が存在する条件はスキップ）．"""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sources", nargs="+", default=list(SOURCES))
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    a = p.parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for source in a.sources:
        for seed in a.seeds:
            if (OUT_ROOT / "p3_single_flip" / source / str(seed) / "result.json").exists():
                print(f"[skip] {source} seed {seed}")
                continue
            print(f"[P3] {source} seed {seed}", flush=True)
            print("保存:", run(source, seed, device), flush=True)


if __name__ == "__main__":
    main()
