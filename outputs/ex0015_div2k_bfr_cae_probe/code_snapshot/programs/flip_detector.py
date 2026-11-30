"""P2（order_010）：B0 の Encoder / Decoder を固定し，受信二値潜在から反転確率を推定する小規模 CNN の学習と評価．

小規模モデルによる実現可能性の予備評価であり，C2（潜在修復）の性能の上限ではない．修復を Decoder に組み込む学習は行わない．

データ:
    学習       : DIV2K Train 0001-0720（256x256 のランダム切り出し・左右上下反転）．B0 の Encoder で z_hat を求め，
                 ミニバッチごとに BER を {0.01, ..., 0.10} から一様に選んで BSC を適用する．
    学習中の監視・閾値の選択 : DIV2K Train 0721-0800（中央 512x512，mask_seed 1）
    評価       : DIV2K Validation（100 枚，8 の倍数の最大中央切り出し，BER 0〜0.10，mask_seed 0．P1 と同一のマスク）
学習率は固定のスケジュール（MultiStepLR）とし，評価には最終エポックのモデルを用いる（holdout による選択は行わない）．

実行例:
    python programs/ex001_div2k_bfr_cae/flip_detector.py --sources b0_ber0.05 b0_ber0.1 --seeds 0 1 2 --parallel 3
"""

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".ai", "ai-dev-kit", "src"))
from data import DIV2K_TRAIN_DIR, ImageFiles, div2k_train_transform, list_div2k  # noqa: E402
from machine_learning_utils import ResultLogger, set_seed  # noqa: E402
from probe_common import (DETECTOR_TRAIN_COUNT, EVAL_BERS, OUT_ROOT, SEEDS, BinnedDetection, eval_masks,  # noqa: E402
                          holdout_dataset, load_source_model, psnr, sample_mask, source_checkpoint, valid_dataset)
from train import git_info  # noqa: E402

TRAIN_BERS = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1]
HP = {"width": 64, "dilations": [1, 2, 4, 8, 1], "lr": 1e-3, "epochs": 60, "milestones": [45], "gamma": 0.1,
      "batch_size": 16, "repeats": 8, "patch_size": 256, "num_workers": 8, "monitor_ber": 0.05, "holdout_mask_seed": 1}


# ===== データ =====
def load_dataloader(seed=0, batch_size=16, cfg=None):
    """検出器の学習用（DIV2K Train 0001-0720）と監視用（0721-0800 の中央 512x512）のデータローダ．

    Args:
        seed (int): シャッフル・データ拡張の乱数シード．
        batch_size (int): 学習のミニバッチサイズ．
        cfg (dict): patch_size, num_workers．
    Returns:
        tuple[DataLoader, DataLoader]: 学習用（(B,3,P,P)），監視用（(1,3,512,512)）．
    """
    set_seed(seed)
    files = list_div2k(DIV2K_TRAIN_DIR, "train")[:DETECTOR_TRAIN_COUNT]
    train_set = ImageFiles(files, div2k_train_transform(cfg["patch_size"]))
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=cfg["num_workers"],
                              generator=torch.Generator().manual_seed(seed), persistent_workers=cfg["num_workers"] > 0,
                              pin_memory=torch.cuda.is_available(), drop_last=True)
    monitor_loader = DataLoader(holdout_dataset(), batch_size=1, shuffle=False, num_workers=4)
    return train_loader, monitor_loader


# ===== モデル =====
class _DilatedRes(nn.Module):
    """膨張畳み込み 2 層の残差ブロック．"""

    def __init__(self, width, dilation):
        """
        Args:
            width (int): チャネル数．
            dilation (int): 膨張率．
        """
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(width, width, 3, 1, dilation, dilation), nn.LeakyReLU(),
                                  nn.Conv2d(width, width, 3, 1, dilation, dilation))

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): 形状 (B, width, h, w)．
        Returns:
            torch.Tensor: 形状 (B, width, h, w)．
        """
        return x + self.body(x)


class FlipDetector(nn.Module):
    """受信二値潜在（±1 に写像）から各ビットの反転のロジットを推定する小規模 CNN（1/8 解像度で動作）．"""

    def __init__(self, latent_channels=128, width=64, dilations=(1, 2, 4, 8, 1)):
        """
        Args:
            latent_channels (int): 潜在チャネル数 C．
            width (int): 中間のチャネル数．
            dilations (Sequence[int]): 残差ブロックごとの膨張率．
        """
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(latent_channels, width, 1), nn.LeakyReLU(),
                                 *[_DilatedRes(width, d) for d in dilations],
                                 nn.Conv2d(width, latent_channels, 1))

    def forward(self, z_noisy):
        """
        Args:
            z_noisy (torch.Tensor): 受信二値潜在．形状 (B, C, h, w)，値は 0 / 1．
        Returns:
            torch.Tensor: 反転のロジット．形状 (B, C, h, w)．
        """
        return self.net(2 * z_noisy - 1)


def load_model(ModelClass, weight_path=None, seed=0, **kwargs):
    """検出器をインスタンス化し，必要に応じて重みを読み込む．

    Args:
        ModelClass (type[nn.Module]): モデルクラス．
        weight_path (str | None): 重み（state_dict または "model" キーを持つチェックポイント）．
        seed (int): 初期化の乱数シード．
        **kwargs: ModelClass の引数．
    Returns:
        nn.Module: モデル．
    """
    set_seed(seed)
    model = ModelClass(**kwargs)
    if weight_path is not None:
        state = torch.load(weight_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"] if "model" in state else state)
    return model


# ===== 学習ループ =====
def loss_func(outputs, teacher_signals):
    """反転マスクに対する二値交差エントロピー（全ビットの平均）．

    Args:
        outputs (torch.Tensor): ロジット (B, C, h, w)．
        teacher_signals (torch.Tensor): 反転マスク (B, C, h, w)．
    Returns:
        torch.Tensor: スカラーの損失．
    """
    return F.binary_cross_entropy_with_logits(outputs, teacher_signals)


def metrics_func(outputs, teacher_signals):
    """ミニバッチの検出指標（閾値 0.5 の適合率・再現率と陽性率）．

    Args:
        outputs (torch.Tensor): ロジット (B, C, h, w)．
        teacher_signals (torch.Tensor): 反転マスク (B, C, h, w)．
    Returns:
        dict[str, float]: precision, recall, positive_rate．
    """
    pred, lab = outputs > 0, teacher_signals.bool()
    tp = (pred & lab).sum().item()
    return {"precision": tp / max(pred.sum().item(), 1), "recall": tp / max(lab.sum().item(), 1),
            "positive_rate": lab.float().mean().item()}


def iteration(model, inputs, teacher_signals, optimizer=None):
    """1 ミニバッチを学習または検証する．

    Args:
        model (FlipDetector): 検出器．
        inputs (torch.Tensor): 受信二値潜在 (B, C, h, w)．
        teacher_signals (torch.Tensor): 反転マスク (B, C, h, w)．
        optimizer (torch.optim.Optimizer | None): None でなければ更新する．
    Returns:
        tuple[dict[str, float], torch.Tensor]: 誤差と指標，ロジット（検出指標の集計用）．
    """
    with torch.set_grad_enabled(optimizer is not None):
        outputs = model(inputs)
        loss = loss_func(outputs, teacher_signals)
    if optimizer is not None:
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return {"loss": loss.item(), **metrics_func(outputs.detach(), teacher_signals)}, outputs.detach()


@torch.no_grad()
def _apply_bsc(z_hat, ber, gen):
    """二値潜在に BSC を適用し，(受信潜在, 反転マスク) を返す．"""
    mask = torch.bernoulli(torch.full_like(z_hat, ber), generator=gen)
    return (z_hat + mask) % 2, mask


def epoch(model, dataloader, optimizer=None, encoder=None, ber_rng=None, mask_gen=None, ber=None, repeats=1):
    """データローダの全データを学習または検証する．

    学習時は 1 つのミニバッチの二値潜在に対して反転マスクを repeats 回抽出し，それぞれで更新する
    （Encoder の計算と画像の読み込みを共有して更新回数を増やす）．

    Args:
        model (FlipDetector): 検出器．
        dataloader (DataLoader): 画像 (B, 3, H, W) を返すデータローダ．
        optimizer (torch.optim.Optimizer | None): None なら検証．
        encoder (nn.Module): 固定した B0 の Encoder．
        ber_rng (np.random.Generator | None): 学習時の BER の抽出．
        mask_gen (torch.Generator): 反転マスクの乱数生成器．
        ber (float | None): 検証時の固定 BER．
        repeats (int): 学習時の 1 ミニバッチあたりの更新回数．
    Returns:
        dict[str, float]: 1 データあたりの平均値と，PR-AUC，ROC-AUC．
    """
    device = next(model.parameters()).device
    model.train(optimizer is not None)
    totals, count, det = {}, 0, BinnedDetection(1000)
    bar = tqdm(dataloader, leave=False, desc="train" if optimizer else "monitor")
    for images in bar:
        images = images.to(device, non_blocking=True)
        with torch.no_grad():
            z_hat = (encoder(images) >= 0.5).float()
        for _ in range(repeats if optimizer is not None else 1):
            p = float(ber_rng.choice(TRAIN_BERS)) if ber is None else ber
            inputs, mask = _apply_bsc(z_hat, p, mask_gen)
            res, logits = iteration(model, inputs, mask, optimizer)
            det.update(torch.sigmoid(logits), mask)
            n = images.shape[0]
            for k, v in res.items():
                totals[k] = totals.get(k, 0.0) + v * n
            count += n
        bar.set_postfix(loss=totals["loss"] / count)
    s = det.summary()
    return {**{k: v / count for k, v in totals.items()}, "pr_auc": s["pr_auc"], "roc_auc": s["roc_auc"]}


def train(target_dir, ModelClass, load_dataloader, epochs, batch_size, seed=0, hp=None):
    """検出器を学習し，ログ・重みを target_dir に保存する（学習済みならスキップ）．

    Args:
        target_dir (Path): 保存先．
        ModelClass (type[nn.Module]): FlipDetector．
        load_dataloader (Callable): (seed, batch_size, cfg) -> (train, monitor)．
        epochs (int): エポック数．
        batch_size (int): ミニバッチサイズ．
        seed (int): 乱数シード（B0 の seed と同じ値を用いる）．
        hp (dict): source（対象の B0）と HP の各値．
    Returns:
        None
    """
    target_dir.mkdir(parents=True, exist_ok=True)
    last_path = target_dir / "last_checkpoint.pth"
    if last_path.exists() and torch.load(last_path, weights_only=False)["epoch"] >= epochs:
        print(f"[skip] 学習済み: {target_dir}")
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    b0 = load_source_model(hp["source"], seed, device)
    train_loader, monitor_loader = load_dataloader(seed, batch_size, hp)
    model = load_model(ModelClass, seed=seed, width=hp["width"], dilations=hp["dilations"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=hp["lr"])
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, hp["milestones"], hp["gamma"])
    ber_rng = np.random.default_rng(seed)
    mask_gen = torch.Generator(device=device).manual_seed(seed * 1_000_003 + 31)
    json.dump({**hp, "seed": seed, "epochs": epochs, "batch_size": batch_size,
               "num_params": sum(p.numel() for p in model.parameters()),
               "b0_checkpoint": str(source_checkpoint(hp["source"], seed)), "git": git_info()},
              open(target_dir / "config.json", "w"), indent=4, ensure_ascii=False)
    logger = ResultLogger()
    keys = ["loss", "precision", "recall", "positive_rate", "pr_auc", "roc_auc"]
    logger.set_names("epoch", "lr", "time_sec", *[f"train_{k}" for k in keys], *[f"val_{k}" for k in keys])

    def monitor():
        gen = torch.Generator(device=device).manual_seed(hp["holdout_mask_seed"] * 1_000_003 + 50_000)
        with torch.no_grad():
            return epoch(model, monitor_loader, None, b0.encoder, None, gen, hp["monitor_ber"])

    with torch.no_grad():
        tr0 = epoch(model, train_loader, None, b0.encoder, ber_rng, mask_gen)
    v0 = monitor()
    logger(0, hp["lr"], 0.0, *[tr0[k] for k in keys], *[v0[k] for k in keys])
    best = v0["loss"]
    for ep in range(1, epochs + 1):
        t0 = time.time()
        lr = optimizer.param_groups[0]["lr"]
        tr = epoch(model, train_loader, optimizer, b0.encoder, ber_rng, mask_gen, repeats=hp["repeats"])
        scheduler.step()
        v = monitor()
        logger(ep, lr, time.time() - t0, *[tr[k] for k in keys], *[v[k] for k in keys])
        print(f"epoch {ep:03d} | train loss {tr['loss']:.5f} AP {tr['pr_auc']:.4f} | "
              f"holdout(BER {hp['monitor_ber']}) loss {v['loss']:.5f} AP {v['pr_auc']:.4f}", flush=True)
        if v["loss"] < best:
            best = v["loss"]
            torch.save(model.state_dict(), target_dir / "best_model.pth")
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "epoch": ep}, last_path)
        logger.save(str(target_dir / "log.json"))


# ===== 評価 =====
@torch.no_grad()
def select_thresholds(det_model, b0, device, bers):
    """holdout（DIV2K Train 0721-0800）で BER ごとに F1 が最大となる確率の閾値を選ぶ．

    Args:
        det_model (FlipDetector): 学習済みの検出器．
        b0 (CAE): 固定した B0．
        device (str): デバイス．
        bers (list[float]): BER（> 0）．
    Returns:
        dict[str, dict]: BER -> best_f1 の結果（threshold と holdout での指標）．
    """
    data = holdout_dataset()
    dets = {b: BinnedDetection() for b in bers}
    gens = {b: eval_masks(device, HP["holdout_mask_seed"], b) for b in bers}
    for i in tqdm(range(len(data)), leave=False, desc="holdout"):
        z_hat = (b0.encoder(data[i].unsqueeze(0).to(device)) >= 0.5).float()
        for b in bers:
            m = sample_mask(z_hat, b, gens[b])
            dets[b].update(torch.sigmoid(det_model((z_hat + m) % 2)), m)
    return {f"{b:g}": dets[b].best_f1() for b in bers}


@torch.no_grad()
def evaluate_valid(det_model, b0, device, bers, thresholds, val_limit=None):
    """DIV2K Validation で検出指標と，推定した反転を補正した場合の PSNR（補助）を求める．

    Args:
        det_model (FlipDetector): 学習済みの検出器．
        b0 (CAE): 固定した B0．
        device (str): デバイス．
        bers (list[float]): 評価する BER（0 を含む）．
        thresholds (dict[str, dict]): select_thresholds の結果．
        val_limit (int | None): 画像の枚数．
    Returns:
        dict[str, dict]: BER ごとの結果．
    """
    data = valid_dataset(val_limit)
    dets = {b: BinnedDetection() for b in bers}
    gens = {b: eval_masks(device, 0, b) for b in bers}
    rows = {b: [] for b in bers}
    for i in tqdm(range(len(data)), leave=False, desc="valid"):
        x = data[i].unsqueeze(0).to(device)
        z_hat = (b0.encoder(x) >= 0.5).float()
        for b in bers:
            m = sample_mask(z_hat, b, gens[b])
            z0 = (z_hat + m) % 2
            prob = torch.sigmoid(det_model(z0))
            dets[b].update(prob, m)
            row = {"psnr_t0": psnr(b0.decode(z0), x)}
            taus = {"0.5": 0.5, "holdout": thresholds[f"{b:g}"]["threshold"] if b > 0 else None}
            for name, tau in taus.items():
                if tau is None:
                    continue
                z1 = (z0 + (prob >= tau).float()) % 2
                row[f"psnr_corrected_{name}"] = psnr(b0.decode(z1), x)
                row[f"bit_errors_{name}"] = int((z1 != z_hat).sum())
            row["bit_errors_t0"] = int(m.sum())
            rows[b].append(row)
    out = {}
    for b in bers:
        det = dets[b]
        summ = det.summary()
        out[f"{b:g}"] = {**summ, "at_0.5": det.at(0.5),
                         "at_holdout_threshold": det.at(thresholds[f"{b:g}"]["threshold"]) if b > 0 else None,
                         "all_normal_baseline": {"precision": float("nan"), "recall": 0.0, "f1": 0.0,
                                                 "accuracy": 1 - summ["positive_rate"],
                                                 "pr_auc_of_random": summ["positive_rate"]},
                         "val_best_f1_not_independent": det.best_f1(),
                         "mean": {k: float(np.mean([r[k] for r in rows[b]])) for k in rows[b][0]},
                         "per_image": rows[b]}
    return out


def run(source, seed, val_limit=None, epochs=None, width=None):
    """1 つの B0 について検出器を学習し，閾値の選択と DIV2K Validation の評価を行う．

    Args:
        source (str): 対象の B0（probe_common.SOURCES のラベル）．
        seed (int): seed．
        val_limit (int | None): 評価画像の枚数（動作確認用）．
        epochs (int | None): エポック数（None は HP["epochs"]）．
        width (int | None): 検出器の中間チャネル数（None は HP["width"]）．
    Returns:
        str: 結果ファイルのパス．
    """
    hp = {**HP, "source": source, "width": width or HP["width"]}
    target = OUT_ROOT / "p2_detector" / f"{source}_w{hp['width']}" / str(seed)
    epochs = epochs or hp["epochs"]
    t0 = time.time()
    train(target, FlipDetector, load_dataloader, epochs, hp["batch_size"], seed, hp)
    t_train = time.time() - t0
    device = "cuda" if torch.cuda.is_available() else "cpu"
    b0 = load_source_model(source, seed, device)
    det = load_model(FlipDetector, target / "last_checkpoint.pth", seed, width=hp["width"],
                     dilations=hp["dilations"]).to(device).eval()
    thresholds = select_thresholds(det, b0, device, [b for b in EVAL_BERS if b > 0])
    results = evaluate_valid(det, b0, device, EVAL_BERS, thresholds, val_limit)
    out = {"probe": "P2_detector", "source": source, "seed": seed, "model": "last_checkpoint.pth（最終エポック）",
           "valid": {"mask_seed": 0, "val_limit": val_limit}, "holdout_thresholds": thresholds,
           "time_sec": {"train": t_train, "eval": time.time() - t0 - t_train}, "git": git_info(), "results": results}
    path = target / "eval_div2k_valid.json"
    json.dump(out, open(path, "w"), indent=1, ensure_ascii=False)
    return str(path)


def _run_job(job):
    """並列実行の子プロセスの入口．"""
    return run(*job)


def main(argv=None):
    """CLI：対象の B0 x seed について P2 を実行する（評価済みの条件はスキップ）．"""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sources", nargs="+", default=["b0_ber0.05", "b0_ber0.1"])
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--parallel", type=int, default=1)
    p.add_argument("--val-limit", type=int)
    p.add_argument("--epochs", type=int)
    p.add_argument("--width", type=int, default=HP["width"])
    a = p.parse_args(argv)
    jobs = [(s, sd, a.val_limit, a.epochs, a.width) for s in a.sources for sd in a.seeds
            if not (OUT_ROOT / "p2_detector" / f"{s}_w{a.width}" / str(sd) / "eval_div2k_valid.json").exists()]
    if a.parallel <= 1:
        for job in jobs:
            print("保存:", _run_job(job), flush=True)
        return
    with ProcessPoolExecutor(max_workers=a.parallel, mp_context=mp.get_context("spawn")) as pool:
        for done in pool.map(_run_job, jobs):
            print("保存:", done, flush=True)


if __name__ == "__main__":
    main()
