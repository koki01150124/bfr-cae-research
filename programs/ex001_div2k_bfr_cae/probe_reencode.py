"""P1（order_010）：再符号化の不一致による反転ビットの推定と簡易補正（学習なし．C3 の予備評価）．

手順（受信潜在 z_t，t = 0 は z_noisy = BSC(z_hat)）:
    r_t     = E(D(z_t))                      Encoder の二値化前の出力（(0,1)）
    s_t     = |r_t - z_t|                    反転らしさのスコア．s_t > 0.5 は bin(r_t) != z_t（不一致）と同値で，
                                             大きいほど Encoder の確信度の高い不一致
    z_{t+1} = z_t XOR 1[s_t > tau]          スコアが閾値 tau を超えるビットのみを補正する（T 回反復）
検出の評価（t = 0）: s_0 と真の反転マスク m をビット単位で比較し，PR-AUC，ROC-AUC，閾値ごとの適合率・再現率・F1 を求める．
補正の評価: 各 tau について t = 0..T の PSNR(x, D(z_t))，真のビット z_hat との不一致数，誤って反転したビット数を記録する．
閾値の選択: DIV2K Train 0721-0800（中央 512x512，mask_seed = HOLDOUT_MASK_SEED）で，t = 1 の PSNR の改善が最大となる tau を
            BER ごとに選び（tau_holdout），DIV2K Validation ではその tau を独立に評価する．
            DIV2K Validation で F1 が最大となる閾値（val_best_f1）は同じデータで選んだ値であり，独立な検証結果ではない．

実行例:
    python programs/ex001_div2k_bfr_cae/probe_reencode.py --sources b0_ber0.05 b0_ber0.1 --seeds 0 1 2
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
from probe_common import (EVAL_BERS, OUT_ROOT, SEEDS, BinnedDetection, eval_masks, holdout_dataset,  # noqa: E402
                          load_source_model, psnr, sample_mask, source_checkpoint, valid_dataset)
from train import git_info  # noqa: E402

TAU_GRID = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]   # 検出の閾値ごとの指標と，holdout での補正の閾値の候補
TRAJ_TAUS = [0.5, 0.7, 0.9]                  # DIV2K Validation で補正の軌跡を記録する固定の閾値（holdout の選択値を加える）
T_MAX = 3
VAL_MASK_SEED = 0
HOLDOUT_MASK_SEED = 1


@torch.no_grad()
def reencode_score(model, z_bits):
    """再符号化のスコア s = |E(D(z)) - z| を返す．

    Args:
        model (CAE): 学習済みモデル．
        z_bits (torch.Tensor): 二値潜在．形状 (1, C, h, w)．
    Returns:
        tuple[torch.Tensor, torch.Tensor]: スコア s（(1, C, h, w)，[0,1]），復元画像 D(z)（(1, 3, H, W)）．
    """
    x_rec = model.decode(z_bits)
    r = model.encoder(x_rec)
    return (r - z_bits).abs(), x_rec


@torch.no_grad()
def correction_trajectory(model, x, z_hat, z0, s0, x0, tau, t_max=T_MAX):
    """閾値 tau で T 回の補正を行い，各反復の PSNR とビットの誤りを返す．

    Args:
        model (CAE): 学習済みモデル．
        x (torch.Tensor): 原画像 (1, 3, H, W)．
        z_hat (torch.Tensor): 送信した二値潜在 (1, C, h, w)．
        z0 (torch.Tensor): 受信した二値潜在 (1, C, h, w)．
        s0 (torch.Tensor): z0 のスコア（再計算を省くため）．
        x0 (torch.Tensor): D(z0)．
        tau (float): 補正の閾値（s > tau のビットを反転）．
        t_max (int): 反復回数 T．
    Returns:
        dict[str, list]: psnr（長さ T+1），bit_errors（z_t != z_hat の数），n_flipped（各反復で反転した数），
            n_wrong_flips（各反復で正しいビットを誤って反転した数）．
    """
    z, s, x_rec = z0, s0, x0
    out = {"psnr": [psnr(x_rec, x)], "bit_errors": [int((z != z_hat).sum())], "n_flipped": [], "n_wrong_flips": []}
    for _ in range(t_max):
        flip = (s > tau).to(z.dtype)
        out["n_flipped"].append(int(flip.sum()))
        out["n_wrong_flips"].append(int((flip.bool() & (z == z_hat)).sum()))
        z = (z + flip) % 2
        s, x_rec = reencode_score(model, z)
        out["psnr"].append(psnr(x_rec, x))
        out["bit_errors"].append(int((z != z_hat).sum()))
    return out


@torch.no_grad()
def select_tau(model, dataset, bers, device, taus=TAU_GRID):
    """holdout で BER ごとに t = 1 の PSNR の改善量が最大となる閾値を選ぶ．

    Args:
        model (CAE): 学習済みモデル．
        dataset (Dataset): holdout_dataset．
        bers (list[float]): BER（> 0）．
        device (str): デバイス．
        taus (list[float]): 閾値の候補．
    Returns:
        dict[str, dict]: BER（文字列）-> {"tau": 選んだ閾値, "gain": {tau: 平均改善量 [dB]}}．
    """
    gains = {b: {t: [] for t in taus} for b in bers}
    gens = {b: eval_masks(device, 1, b) for b in bers}
    for i in tqdm(range(len(dataset)), leave=False, desc="holdout"):
        x = dataset[i].unsqueeze(0).to(device)
        z_hat = (model.encoder(x) >= 0.5).float()
        for b in bers:
            z0 = (z_hat + sample_mask(z_hat, b, gens[b])) % 2
            s0, x0 = reencode_score(model, z0)
            p0 = psnr(x0, x)
            for t in taus:
                z1 = (z0 + (s0 > t).float()) % 2
                gains[b][t].append(psnr(model.decode(z1), x) - p0)
    out = {}
    for b in bers:
        g = {t: float(np.mean(v)) for t, v in gains[b].items()}
        out[f"{b:g}"] = {"tau": max(g, key=g.get), "gain": {f"{t:g}": v for t, v in g.items()}}
    return out


def _summarize_traj(per_image):
    """画像ごとの軌跡を，反復ごとの画像平均にまとめる．"""
    keys = per_image[0].keys()
    return {k: np.mean([r[k] for r in per_image], axis=0).tolist() for k in keys}


@torch.no_grad()
def evaluate_valid(model, dataset, bers, taus_by_ber, device, example_index=0):
    """DIV2K Validation で検出（t = 0）と補正の軌跡を評価する．

    Args:
        model (CAE): 学習済みモデル．
        dataset (Dataset): valid_dataset．
        bers (list[float]): 評価する BER（0 を含む）．
        taus_by_ber (dict[float, list[float]]): BER ごとに軌跡を記録する閾値．
        device (str): デバイス．
        example_index (int): 可視化用の例を保存する画像の番号．
    Returns:
        tuple[dict, dict]: BER ごとの結果，可視化用の配列（numpy）．
    """
    dets = {b: BinnedDetection() for b in bers}
    trajs = {b: {t: [] for t in taus_by_ber[b]} for b in bers}
    t0 = {b: [] for b in bers}
    gens = {b: eval_masks(device, VAL_MASK_SEED, b) for b in bers}
    examples = {}
    for i in tqdm(range(len(dataset)), leave=False, desc="valid"):
        x = dataset[i].unsqueeze(0).to(device)
        z_hat = (model.encoder(x) >= 0.5).float()
        for b in bers:
            m = sample_mask(z_hat, b, gens[b])
            z0 = (z_hat + m) % 2
            s0, x0 = reencode_score(model, z0)
            dets[b].update(s0, m)
            t0[b].append({"psnr": psnr(x0, x), "mismatch": int((s0 > 0.5).sum()), "num_bits": z0.numel(),
                          "num_flips": int(m.sum()), "file": dataset.files[i].name})
            for tau in taus_by_ber[b]:
                trajs[b][tau].append(correction_trajectory(model, x, z_hat, z0, s0, x0, tau))
            if i == example_index:
                examples[f"ber{b:g}"] = {"mask": m[0].cpu().numpy().astype(np.uint8),
                                         "score": s0[0].cpu().numpy().astype(np.float16)}
    results = {}
    for b in bers:
        det = dets[b]
        results[f"{b:g}"] = {
            "detection_t0": {**det.summary(), "at_tau": {f"{t:g}": det.at(t) for t in TAU_GRID},
                             "val_best_f1_not_independent": det.best_f1()},
            "t0_per_image": t0[b],
            "mismatch_rate": float(sum(r["mismatch"] for r in t0[b]) / sum(r["num_bits"] for r in t0[b])),
            "trajectory": {f"{t:g}": {"mean": _summarize_traj(v), "per_image_psnr": [r["psnr"] for r in v]}
                           for t, v in trajs[b].items()},
            "hist": det.state(),
        }
    return results, examples


def run(source, seed, bers, val_limit, holdout_limit, device):
    """1 モデルについて閾値の選択と DIV2K Validation の評価を行い，結果を保存する．

    Args:
        source (str): 対象モデルのラベル．
        seed (int): seed．
        bers (list[float]): 評価する BER．
        val_limit (int | None): DIV2K Validation の枚数（None は 100 枚）．
        holdout_limit (int | None): holdout の枚数（None は 80 枚）．
        device (str): デバイス．
    Returns:
        Path: 結果ファイルのパス．
    """
    out_dir = OUT_ROOT / "p1_reencode" / source / str(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    start = time.time()
    model = load_source_model(source, seed, device)
    positive = [b for b in bers if b > 0]
    selected = select_tau(model, holdout_dataset(limit=holdout_limit), positive, device)
    t_select = time.time() - start
    taus_by_ber = {b: sorted(set(TRAJ_TAUS) | ({selected[f"{b:g}"]["tau"]} if b > 0 else set())) for b in bers}
    valid = valid_dataset(val_limit)
    results, examples = evaluate_valid(model, valid, bers, taus_by_ber, device)
    hists = {k: v.pop("hist") for k, v in results.items()}
    np.savez_compressed(out_dir / "hist.npz", **{f"{k}_{n}": np.array(h[n]) for k, h in hists.items()
                                                 for n in ("pos", "neg")})
    np.savez_compressed(out_dir / "example.npz", **{f"{k}_{n}": v for k, d in examples.items() for n, v in d.items()},
                        image_file=np.array(valid.files[0].name))
    out = {"probe": "P1_reencode", "source": source, "seed": seed, "checkpoint": str(source_checkpoint(source, seed)),
           "valid": {"num_images": len(valid), "files": [f.name for f in valid.files], "crop": "8 の倍数の最大中央切り出し",
                     "mask_seed": VAL_MASK_SEED},
           "holdout": {"files": "DIV2K Train 0721-0800", "crop": 512, "mask_seed": HOLDOUT_MASK_SEED,
                       "limit": holdout_limit},
           "tau_grid": TAU_GRID, "traj_taus": TRAJ_TAUS, "t_max": T_MAX, "tau_holdout": selected,
           "time_sec": {"select": t_select, "total": time.time() - start}, "git": git_info(), "results": results}
    path = out_dir / "result.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    return path


def main(argv=None):
    """CLI：指定した対象モデル x seed について P1 を実行する（結果が存在する条件はスキップ）．"""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sources", nargs="+", default=["b0_ber0.05", "b0_ber0.1"])
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--bers", nargs="+", type=float, default=EVAL_BERS)
    p.add_argument("--val-limit", type=int)
    p.add_argument("--holdout-limit", type=int)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for source in a.sources:
        for seed in a.seeds:
            if (OUT_ROOT / "p1_reencode" / source / str(seed) / "result.json").exists() and not a.overwrite:
                print(f"[skip] {source} seed {seed}")
                continue
            print(f"[P1] {source} seed {seed}", flush=True)
            print("保存:", run(source, seed, a.bers, a.val_limit, a.holdout_limit, device), flush=True)


if __name__ == "__main__":
    main()
