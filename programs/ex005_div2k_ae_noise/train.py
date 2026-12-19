"""order_020：特徴量にノイズを加えた AE の追加学習（ex003 の AE から，ρ = 0.03，0.1）．

実験条件（order_020 の「実験計画」3.4，5.3）:
    初期値   : ex003 の AE（Theis 構造，D = 96，seed 0，1,000,000 更新の final_model.pth）
    順伝播   : x̂ = d(z + ñ)，ñ ~ N(0, (ρ/D) · mean‖z‖² · I)（model.NoisyAE）
    損失     : MSE（画素値 0〜1 換算，クリップ前）．ex003 の AE と同じ
    最適化   : Adam（β，ε は既定値），学習率 1e-5（固定），batch size 32，勾配のクリップなし
    更新数   : 200,000（1 エポック = 5,000 更新 × 40 エポック）
    数値精度 : TF32 を有効にする（ex003 の AE の学習と同じ）
    記録     : エポックごとに，学習（ノイズあり）の損失と PSNR，検証パッチの PSNR（ノイズあり，なし），‖z‖ の平均，
               検証パッチの特徴量の共分散の固有値の上位 8 成分の割合．0 エポック目の学習データは最初の 50 ミニバッチで評価する．
    異常の判定（該当したら学習を止め，aborted.json に理由を書く．order_020 の追加の指示（3）で変更）:
        損失が NaN または無限大，ノイズありの検証 PSNR が 0 エポック目より下がった状態が 3 エポック続く，
        ‖z‖ の平均が 0 エポック目の 1/3 未満または 100 倍超．
        （当初の判定「ノイズなしの検証 PSNR が 3 dB 以上下がる」「‖z‖ の 3 倍超」は，ノイズを加えた学習で想定どおりに
        起きる変化を異常としたため変更した．止まった条件は aborted.json を aborted_v1.json に移して再開する．）
保存先: outputs/ex005_div2k_ae_noise/ae_noise/rho{ρ}_lr1e-05_bs32/{seed}/
    config.json，log.json，checkpoint.pth（再開用），best_model.pth（ノイズありの検証 PSNR が最高．order_020 の追加の指示（3）で変更），final_model.pth，
    finished.json または aborted.json，train.log

実行例（プロジェクトのルートから）:
    .venv_pytorch/bin/python programs/ex005_div2k_ae_noise/train.py --trial 500   # 試走（保存先は outputs/.../trial）
    .venv_pytorch/bin/python programs/ex005_div2k_ae_noise/train.py --parallel 2
"""

import argparse
import itertools
import json
import math
import multiprocessing as mp
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.append(str(Path(__file__).resolve().parents[1] / "ex0032_kodak_vpcae_structure"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".ai", "ai-dev-kit", "src"))
from data import load_dataloader  # noqa: E402
from ext import PROJECT_ROOT, d3, set_precision, v3  # noqa: E402
from machine_learning_utils import ResultLogger  # noqa: E402
from model import NoisyAE, load_model  # noqa: E402

EXP_NAME = "ex005_div2k_ae_noise"
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / EXP_NAME
INIT_WEIGHT = PROJECT_ROOT / "outputs" / "ex003_kodak_vpcae_theis" / "ae_theis" / "lr0.0001_bs32" / "0" / "final_model.pth"

# order_020：探索空間と seed
SEARCH_SPACE = {"rho": [0.03, 0.1], "lr": [1e-5], "batch_size": [32]}
SEEDS = [0]
EPOCHS = 40
ITERS_PER_EPOCH = 5000
INIT_TRAIN_BATCHES = 50
ABORT_PSNR_EPOCHS = 3      # ノイズありの検証 PSNR が 0 エポック目より下がった状態が続くエポック数
ABORT_Z_LOW, ABORT_Z_HIGH = 1 / 3, 100.0
LOG_NAMES = ["epoch", "step", "elapsed_sec", "train_loss", "train_psnr", "val_loss", "val_psnr_noisy", "val_psnr_clean",
             "val_z_norm", "val_top8_energy"]


def run_dir(rho, lr, batch_size, seed, root=OUTPUT_ROOT):
    """学習結果の保存先を返す．

    Returns:
        Path: {root}/ae_noise/rho{rho}_lr{lr}_bs{batch_size}/{seed}/．
    """
    return Path(root) / "ae_noise" / f"rho{rho:g}_lr{lr:.0e}_bs{batch_size}" / str(seed)


def loss_func(outputs, teacher_signals):
    """MSE（画素値 0〜1 換算，全画素の平均）を計算する．

    Args:
        outputs (tuple[torch.Tensor, torch.Tensor]): モデルの出力（復元画像 (B,3,H,W)，特徴量）．
        teacher_signals (torch.Tensor): 原画像 (B,3,H,W)，0〜255．
    Returns:
        torch.Tensor: 1 データあたりの MSE（スカラー）．
    """
    return (((outputs[0] - teacher_signals) / 255.0) ** 2).mean()


@torch.no_grad()
def metrics_func(outputs, teacher_signals):
    """0〜255 にクリップした復元画像の PSNR と，特徴量の ‖z‖ の平均を計算する．

    Args:
        outputs (tuple[torch.Tensor, torch.Tensor]): モデルの出力．
        teacher_signals (torch.Tensor): 原画像 (B,3,H,W)．
    Returns:
        dict[str, float]: "psnr"（画像ごとの PSNR のミニバッチ平均），"z_norm"．
    """
    x_hat = outputs[0].clamp(0, 255)
    mse = ((x_hat - teacher_signals) ** 2).flatten(1).mean(1).clamp_min(1e-10)
    rows = d3.latent_to_rows(outputs[1])
    return {"psnr": (10 * torch.log10(255.0 ** 2 / mse)).mean().item(), "z_norm": rows.pow(2).sum(1).sqrt().mean().item()}


def iteration(model, inputs, teacher_signals, optimizer=None, noisy=True):
    """1 ミニバッチを学習または検証する．

    Args:
        model (NoisyAE): モデル．
        inputs (torch.Tensor): 入力画像 (B,3,128,128)，0〜255．
        teacher_signals (torch.Tensor): 教師信号（入力と同一）．
        optimizer (torch.optim.Optimizer | None): None なら検証（勾配を計算しない）．
        noisy (bool): 特徴量にノイズを加えるか．
    Returns:
        dict[str, float]: "loss"，"psnr"，"z_norm"．
    """
    with torch.set_grad_enabled(optimizer is not None):
        outputs = model(inputs, noisy)
        loss = loss_func(outputs, teacher_signals)
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return {"loss": loss.item(), **metrics_func(outputs, teacher_signals)}


def epoch(model, dataloader, optimizer=None, noisy=True, max_batches=None, desc=""):
    """1 つの DataLoader の全データ（max_batches があればその数まで）を学習または検証する．

    Args:
        model (NoisyAE): モデル．
        dataloader (DataLoader): (inputs, teacher_signals) を返す DataLoader．
        optimizer (torch.optim.Optimizer | None): None なら検証．
        noisy (bool): 特徴量にノイズを加えるか．
        max_batches (int | None): 処理するミニバッチの上限．
        desc (str): tqdm の表示名．
    Returns:
        dict[str, float]: 1 データあたりの平均（"loss"，"psnr"，"z_norm"）．
    """
    model.train(optimizer is not None)
    device = next(model.parameters()).device
    total, n = {}, 0
    bar = tqdm(dataloader, leave=False, desc=desc, mininterval=10, total=max_batches or len(dataloader))
    for i, (inputs, teacher) in enumerate(bar):
        if max_batches is not None and i >= max_batches:
            break
        inputs, teacher = inputs.to(device, non_blocking=True), teacher.to(device, non_blocking=True)
        res = iteration(model, inputs, teacher, optimizer, noisy)
        b = inputs.shape[0]
        for k, v in res.items():
            total[k] = total.get(k, 0.0) + v * b
        n += b
        bar.set_postfix({k: f"{v / n:.4g}" for k, v in total.items()})
    bar.close()
    return {k: v / n for k, v in total.items()}


@torch.no_grad()
def top8_energy(model, patches):
    """検証パッチの特徴量の共分散の固有値のうち，上位 8 成分の割合を求める．

    Args:
        model (NoisyAE): モデル．
        patches (torch.Tensor): 検証パッチ (200,3,128,128)，0〜255．
    Returns:
        float: 上位 8 成分の固有値の和 / 固有値の総和．
    """
    model.eval()
    rows = v3.encode_rows(model.ae, patches).double()
    lam = torch.linalg.eigvalsh(torch.cov(rows.T)).flip(0).clamp_min(0)
    return float(lam[:8].sum() / lam.sum())


def validate(model, val_loader, patches):
    """検証パッチをノイズあり，なしの両方で評価する．

    Args:
        model (NoisyAE): モデル．
        val_loader (DataLoader): 検証用．
        patches (torch.Tensor): 検証パッチ（固有値の計算用）．
    Returns:
        dict[str, float]: loss，psnr_noisy，psnr_clean，z_norm，top8．
    """
    noisy = epoch(model, val_loader, None, True, None, "val noisy")
    clean = epoch(model, val_loader, None, False, None, "val clean")
    return {"loss": noisy["loss"], "psnr_noisy": noisy["psnr"], "psnr_clean": clean["psnr"], "z_norm": clean["z_norm"],
            "top8": top8_energy(model, patches)}


def abort_reason(logger):
    """異常の判定を行う．

    Args:
        logger (ResultLogger): これまでの記録（エポック 0 を含む）．
    Returns:
        str | None: 学習を止める理由．異常がなければ None．
    """
    if not math.isfinite(logger["train_loss"][-1]):
        return "損失が NaN または無限大"
    psnr0, z0 = logger["val_psnr_noisy"][0], logger["val_z_norm"][0]
    recent = logger["val_psnr_noisy"][-ABORT_PSNR_EPOCHS:]
    if len(logger["val_psnr_noisy"]) > ABORT_PSNR_EPOCHS and all(p < psnr0 for p in recent):
        return f"ノイズありの検証 PSNR が 0 エポック目より下がった状態が {ABORT_PSNR_EPOCHS} エポック続いた"
    ratio = logger["val_z_norm"][-1] / z0
    if ratio < ABORT_Z_LOW or ratio > ABORT_Z_HIGH:
        return f"‖z‖ の平均が 0 エポック目の {ratio:.3f} 倍になった"
    return None


def _log_line(target_dir, text):
    """標準出力と train.log に 1 行書く．

    Args:
        target_dir (Path): 保存先．
        text (str): 出力する文字列．
    """
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {text}"
    print(line, flush=True)
    with open(Path(target_dir) / "train.log", "a") as f:
        f.write(line + "\n")


def _save_checkpoint(path, model, optimizer, state, history):
    """再開用のチェックポイントを保存する（一時ファイル経由）．

    Args:
        path (Path): 保存先．
        model (NoisyAE): モデル．
        optimizer (torch.optim.Optimizer): Adam．
        state (dict): 通算の状態．
        history (dict): ResultLogger の履歴．
    """
    tmp = Path(str(path) + ".tmp")
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "state": state, "logger": history,
                "rng": {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all(),
                        "numpy": np.random.get_state()}}, tmp)
    os.replace(tmp, path)


def _setup(target_dir, hparams, epochs, batch_size, seed):
    """モデル（ex003 の AE を読み込む），最適化手法，DataLoader，ロガーを用意し，config.json を保存する．

    Args:
        target_dir (Path): 保存先．
        hparams (dict): {"rho", "lr", "iters_per_epoch"}．
        epochs (int): エポック数．
        batch_size (int): ミニバッチサイズ．
        seed (int): 乱数シード．
    Returns:
        tuple: (model, optimizer, train_loader, val_loader, logger)．
    """
    train_loader, val_loader = load_dataloader(seed, batch_size, samples_per_epoch=batch_size * hparams["iters_per_epoch"])
    model = load_model(NoisyAE, str(INIT_WEIGHT), seed, rho=hparams["rho"]).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=hparams["lr"])
    logger = ResultLogger()
    logger.set_names(*LOG_NAMES)
    json.dump({"hparams": hparams, "seed": seed, "epochs": epochs, "batch_size": batch_size,
               "max_updates": epochs * hparams["iters_per_epoch"], "init_weight": str(INIT_WEIGHT.relative_to(PROJECT_ROOT)),
               "optimizer": "Adam", "lr_schedule": "constant", "grad_clip": None,
               "noise": "z + N(0, (rho/D) * mean_batch ||z||^2 * I), variance detached", "loss": "MSE on [0,1] scale",
               "abort": {"noisy_psnr_below_epoch0_epochs": ABORT_PSNR_EPOCHS, "z_ratio_low": ABORT_Z_LOW,
                         "z_ratio_high": ABORT_Z_HIGH, "changed": "order_020 追加の指示（3）"},
               "tf32": True, "torch": torch.__version__, "python": platform.python_version(),
               "gpu": torch.cuda.get_device_name(0)}, open(target_dir / "config.json", "w"), indent=2)
    return model, optimizer, train_loader, val_loader, logger


def train(target_dir, hparams, epochs, batch_size, seed=0):
    """ノイズを加えて AE を追加学習する．チェックポイントがあれば再開する．異常があれば止める．

    Args:
        target_dir (Path): 保存先．
        hparams (dict): {"rho", "lr", "iters_per_epoch"}．
        epochs (int): エポック数．
        batch_size (int): ミニバッチサイズ．
        seed (int): 乱数シード．
    Returns:
        None
    """
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    set_precision(True)
    model, optimizer, train_loader, val_loader, logger = _setup(target_dir, hparams, epochs, batch_size, seed)
    patches = d3.valid_patches()
    ckpt_path = target_dir / "checkpoint.pth"
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cuda", weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        state, logger.history = ckpt["state"], ckpt["logger"]
        torch.set_rng_state(ckpt["rng"]["torch"].cpu())
        torch.cuda.set_rng_state_all([s.cpu() for s in ckpt["rng"]["cuda"]])
        np.random.set_state(ckpt["rng"]["numpy"])
        _log_line(target_dir, f"再開: epoch {state['epoch']}, step {state['step']}")
    else:
        tr = epoch(model, train_loader, None, True, INIT_TRAIN_BATCHES, "init train")
        va = validate(model, val_loader, patches)
        state = {"epoch": 0, "step": 0, "elapsed_sec": 0.0}
        logger(0, 0, 0.0, tr["loss"], tr["psnr"], va["loss"], va["psnr_noisy"], va["psnr_clean"], va["z_norm"], va["top8"])
        _log_line(target_dir, f"epoch 0（初期状態）val psnr noisy {va['psnr_noisy']:.2f} clean {va['psnr_clean']:.2f} "
                              f"z {va['z_norm']:.3f} top8 {va['top8']:.3f}")

    for ep in range(state["epoch"] + 1, epochs + 1):
        t0 = time.time()
        tr = epoch(model, train_loader, optimizer, True, None, f"rho{hparams['rho']:g} ep{ep}")
        va = validate(model, val_loader, patches)
        state["epoch"], state["step"] = ep, state["step"] + hparams["iters_per_epoch"]
        state["elapsed_sec"] += time.time() - t0
        logger(ep, state["step"], state["elapsed_sec"], tr["loss"], tr["psnr"], va["loss"], va["psnr_noisy"],
               va["psnr_clean"], va["z_norm"], va["top8"])
        if va["psnr_noisy"] >= max(logger["val_psnr_noisy"][1:]):
            torch.save(model.state_dict(), target_dir / "best_model.pth")
        _save_checkpoint(ckpt_path, model, optimizer, state, logger.history)
        logger.save(target_dir / "log.json")
        _log_line(target_dir, f"epoch {ep}/{epochs} step {state['step']} | train loss {tr['loss']:.6f} psnr {tr['psnr']:.2f} | "
                              f"val psnr noisy {va['psnr_noisy']:.2f} clean {va['psnr_clean']:.2f} z {va['z_norm']:.3f} "
                              f"top8 {va['top8']:.3f} | {time.time() - t0:.0f}s")
        reason = abort_reason(logger)
        if reason:
            torch.save(model.state_dict(), target_dir / "final_model.pth")
            json.dump({"step": state["step"], "reason": reason}, open(target_dir / "aborted.json", "w"), indent=2,
                      ensure_ascii=False)
            _log_line(target_dir, f"異常のため学習を止めた: {reason}")
            return

    torch.save(model.state_dict(), target_dir / "final_model.pth")
    json.dump({"step": state["step"], "epochs": epochs, "elapsed_sec": state["elapsed_sec"],
               "final_val_psnr_clean": logger["val_psnr_clean"][-1], "best_val_psnr_clean": max(logger["val_psnr_clean"][1:])},
              open(target_dir / "finished.json", "w"), indent=2)
    _log_line(target_dir, "学習終了")


def _run(job):
    """並列実行用：1 条件を学習する．

    Args:
        job (tuple): (rho, lr, batch_size, seed, epochs, iters_per_epoch, root)．
    Returns:
        str: 保存先．
    """
    rho, lr, bs, seed, epochs, iters, root = job
    target = run_dir(rho, lr, bs, seed, root)
    train(target, {"rho": rho, "lr": lr, "iters_per_epoch": iters}, epochs, bs, seed)
    return str(target)


def main(argv=None):
    """全条件（ρ × 学習率 × batch size × seed）を学習する．"""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--parallel", type=int, default=2)
    p.add_argument("--trial", type=int, default=0, help="試走：1 エポックの更新数（1 エポックだけ実行，保存先は outputs/.../trial）")
    args = p.parse_args(argv)
    epochs, iters, root = (EPOCHS, ITERS_PER_EPOCH, OUTPUT_ROOT) if not args.trial else (1, args.trial, OUTPUT_ROOT / "trial")
    jobs = []
    for rho, lr, bs, seed in itertools.product(SEARCH_SPACE["rho"], SEARCH_SPACE["lr"], SEARCH_SPACE["batch_size"], args.seeds):
        target = run_dir(rho, lr, bs, seed, root)
        if (target / "finished.json").exists() or (target / "aborted.json").exists():
            print(f"[skip] 終了済み: {target}")
            continue
        jobs.append((rho, lr, bs, seed, epochs, iters, root))
    ctx = mp.get_context("spawn")
    pending, running = list(jobs), []
    while pending or running:
        while pending and len(running) < max(args.parallel, 1):
            proc = ctx.Process(target=_run, args=(pending.pop(0),))
            proc.start()
            running.append(proc)
        time.sleep(10)
        for proc in [q for q in running if not q.is_alive()]:
            running.remove(proc)
            print(f"[done] pid {proc.pid} exit {proc.exitcode}", flush=True)


if __name__ == "__main__":
    main()
