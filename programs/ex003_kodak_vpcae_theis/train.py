"""order_016：VP-CAE の AE（Theis 構造と 3 層構造，D = 96）の学習．

実験条件（order_016 の「実験計画」5.3 節）:
    損失     : MSE（画素値を 0〜1 に換算した全画素の平均）．クリップ前の出力で計算し，勾配の近似は用いない．
    最適化   : Adam（β，ε は既定値），batch size 32，勾配のクリップなし
    学習率   : 1e-4 で開始し，1 度だけ 1e-5 に下げる．エポックごとの検証 PSNR について，直近 10 エポックで
               最高値の更新幅が 0.05 dB 未満になった時点で下げる．800,000 更新までに条件を満たさなければ 800,000 更新で下げる．
    更新数   : 1,000,000（1 エポック = 5,000 更新 × 200 エポック．再現 CAE と同じ）
    seed     : 0，1，2（パラメータの初期値とデータの順序）
    数値精度 : TF32 を有効にする（再現 CAE と同じ）
    評価に用いる重み: final_model.pth（1,000,000 更新時点）．best_model.pth（検証 PSNR 最大）は記録用．
保存先: outputs/ex003_kodak_vpcae_theis/ae_{arch}/lr0.0001_bs32/{seed}/
    config.json，log.json（エポックごとの学習・検証の指標），checkpoint.pth（再開用：モデル，Adam の状態，乱数状態），
    best_model.pth，final_model.pth，finished.json，train.log
中断後は同じコマンドで checkpoint.pth から再開する（データの切り出しの乱数は再開時に引き継がれないため，
再開した場合は中断しない学習とビット単位では一致しない）．finished.json がある条件は飛ばす．

実行例:
    .venv_pytorch/bin/python programs/ex003_kodak_vpcae_theis/train.py --archs theis --seeds 0 1 2 --parallel 3
    .venv_pytorch/bin/python programs/ex003_kodak_vpcae_theis/train.py --trial 200   # 試走（保存先は outputs/.../trial）
"""

import argparse
import itertools
import json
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
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".ai", "ai-dev-kit", "src"))
from common import OUTPUT_ROOT, set_precision  # noqa: E402
from data import load_dataloader  # noqa: E402
from machine_learning_utils import ResultLogger  # noqa: E402
from model import ARCHS, LATENT_CHANNELS, MODEL_CLASSES, load_model  # noqa: E402

# order_016：探索空間と seed
SEARCH_SPACE = {"arch": list(ARCHS), "lr": [1e-4], "batch_size": [32]}
SEEDS = [0, 1, 2]
EPOCHS = 200
ITERS_PER_EPOCH = 5000
LR_FINAL = 1e-5
PLATEAU_WINDOW = 10      # エポック
PLATEAU_MIN_GAIN = 0.05  # dB
LR_DROP_DEADLINE = 800_000
LOG_NAMES = ["epoch", "step", "lr", "elapsed_sec", "train_loss", "train_psnr", "val_loss", "val_psnr"]


def run_dir(arch, lr, batch_size, seed, root=OUTPUT_ROOT):
    """学習結果の保存先を返す．

    Returns:
        Path: {root}/ae_{arch}/lr{lr}_bs{batch_size}/{seed}/．
    """
    return Path(root) / f"ae_{arch}" / f"lr{lr:g}_bs{batch_size}" / str(seed)


def loss_func(outputs, teacher_signals):
    """MSE（画素値 0〜1 換算，全画素の平均）を計算する．

    Args:
        outputs (tuple[torch.Tensor, torch.Tensor]): モデルの出力（復元画像 (B,3,H,W)（0〜255，クリップ前），潜在）．
        teacher_signals (torch.Tensor): 原画像．形状 (B,3,H,W)，0〜255．
    Returns:
        torch.Tensor: 1 データあたりの MSE（スカラー）．
    """
    return (((outputs[0] - teacher_signals) / 255.0) ** 2).mean()


def metrics_func(outputs, teacher_signals):
    """0〜255 にクリップした復元画像の PSNR を計算する．

    Args:
        outputs (tuple[torch.Tensor, torch.Tensor]): モデルの出力．
        teacher_signals (torch.Tensor): 原画像．形状 (B,3,H,W)．
    Returns:
        dict[str, float]: "psnr"（画像ごとの PSNR [dB] のミニバッチ平均）．
    """
    x_hat = outputs[0].detach().clamp(0, 255)
    mse = ((x_hat - teacher_signals) ** 2).flatten(1).mean(1).clamp_min(1e-10)
    return {"psnr": (10 * torch.log10(255.0 ** 2 / mse)).mean().item()}


def iteration(model, inputs, teacher_signals, optimizer=None):
    """1 ミニバッチを学習または検証する．

    Args:
        model (torch.nn.Module): AE．
        inputs (torch.Tensor): 入力画像 (B,3,128,128)，0〜255．
        teacher_signals (torch.Tensor): 教師信号（入力と同一）．
        optimizer (torch.optim.Optimizer | None): None なら検証（勾配を計算しない）．
    Returns:
        dict[str, float]: "loss"，"psnr"．
    """
    with torch.set_grad_enabled(optimizer is not None):
        outputs = model(inputs)
        loss = loss_func(outputs, teacher_signals)
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return {"loss": loss.item(), **metrics_func(outputs, teacher_signals)}


def epoch(model, dataloader, optimizer=None, position=0, desc=""):
    """1 つの DataLoader の全データを学習または検証する．

    Args:
        model (torch.nn.Module): AE．
        dataloader (DataLoader): (inputs, teacher_signals) を返す DataLoader．
        optimizer (torch.optim.Optimizer | None): None なら検証．
        position (int): tqdm の表示位置．
        desc (str): tqdm の表示名．
    Returns:
        dict[str, float]: 1 データあたりの平均（"loss"，"psnr"）．
    """
    model.train(optimizer is not None)
    device = next(model.parameters()).device
    total, n = {}, 0
    bar = tqdm(dataloader, leave=False, position=position, desc=desc, mininterval=5)
    for inputs, teacher in bar:
        inputs, teacher = inputs.to(device, non_blocking=True), teacher.to(device, non_blocking=True)
        res = iteration(model, inputs, teacher, optimizer)
        b = inputs.shape[0]
        for k, v in res.items():
            total[k] = total.get(k, 0.0) + v * b
        n += b
        bar.set_postfix({k: f"{v / n:.4g}" for k, v in total.items()})
    return {k: v / n for k, v in total.items()}


def should_drop_lr(val_psnr, step):
    """学習率を 1e-5 に下げるかを判定する．

    Args:
        val_psnr (list[float]): エポック 1, 2, … の検証 PSNR（エポック 0 を含まない）．
        step (int): これまでの更新数．
    Returns:
        str | None: 下げる理由（"plateau" または "deadline"），下げない場合は None．
    """
    if len(val_psnr) > PLATEAU_WINDOW and max(val_psnr) - max(val_psnr[:-PLATEAU_WINDOW]) < PLATEAU_MIN_GAIN:
        return "plateau"
    if step >= LR_DROP_DEADLINE:
        return "deadline"
    return None


def _log_line(target_dir, text):
    """標準出力と train.log に 1 行書く．

    Args:
        target_dir (Path): 保存先．
        text (str): 出力する文字列．
    Returns:
        None
    """
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {text}"
    print(line, flush=True)
    with open(Path(target_dir) / "train.log", "a") as f:
        f.write(line + "\n")


def _save_checkpoint(path, model, optimizer, state, history):
    """再開用のチェックポイントを保存する（書き込み途中の破損を防ぐため一時ファイル経由）．

    Args:
        path (Path): 保存先．
        model (torch.nn.Module): モデル．
        optimizer (torch.optim.Optimizer): Adam．
        state (dict): 通算の状態（epoch，step，lr_drop など）．
        history (dict): ResultLogger の履歴．
    Returns:
        None
    """
    tmp = Path(str(path) + ".tmp")
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "state": state, "logger": history,
                "rng": {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all(),
                        "numpy": np.random.get_state()}}, tmp)
    os.replace(tmp, path)


def train(target_dir, ModelClass, load_dataloader, epochs, batch_size, seed=0, hparams=None, position=0):
    """AE を学習する．チェックポイントがあれば再開する．

    Args:
        target_dir (Path): 保存先．
        ModelClass (type): TheisAE または ThreeLayerAE．
        load_dataloader (callable): (seed, batch_size, samples_per_epoch) を受け取り DataLoader の組を返す関数．
        epochs (int): エポック数．
        batch_size (int): ミニバッチサイズ．
        seed (int): 乱数シード．
        hparams (dict): {"arch", "lr", "iters_per_epoch"}．
        position (int): tqdm の表示位置．
    Returns:
        None
    """
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    set_precision(True)
    iters = hparams["iters_per_epoch"]
    train_loader, val_loader = load_dataloader(seed, batch_size, samples_per_epoch=batch_size * iters)
    model = load_model(ModelClass, seed=seed, latent_channels=LATENT_CHANNELS)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=hparams["lr"])
    logger = ResultLogger()
    logger.set_names(*LOG_NAMES)
    state = {"epoch": 0, "step": 0, "elapsed_sec": 0.0, "lr_drop": None}
    ckpt_path = target_dir / "checkpoint.pth"
    json.dump({"hparams": hparams, "seed": seed, "epochs": epochs, "batch_size": batch_size, "max_updates": epochs * iters,
               "latent_channels": LATENT_CHANNELS, "optimizer": "Adam", "grad_clip": None, "lr_final": LR_FINAL,
               "lr_rule": {"window_epochs": PLATEAU_WINDOW, "min_gain_db": PLATEAU_MIN_GAIN, "deadline": LR_DROP_DEADLINE},
               "loss": "MSE on [0,1] scale, unclipped output", "tf32": True,
               "dataset": "DIV2K train 800 (max side 1536, theis-cae), val: DIV2K valid 200 fixed patches (seed 0)",
               "torch": torch.__version__, "python": platform.python_version(),
               "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None},
              open(target_dir / "config.json", "w"), indent=2)

    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        state, logger.history = ckpt["state"], ckpt["logger"]
        torch.set_rng_state(ckpt["rng"]["torch"].cpu())
        torch.cuda.set_rng_state_all([s.cpu() for s in ckpt["rng"]["cuda"]])
        np.random.set_state(ckpt["rng"]["numpy"])
        _log_line(target_dir, f"再開: epoch {state['epoch']}, step {state['step']}, lr_drop {state['lr_drop']}")
    else:  # 0 エポック目（初期状態）の評価
        tr = epoch(model, train_loader, None, position, "init train")
        va = epoch(model, val_loader, None, position, "init val")
        logger(0, 0, hparams["lr"], 0.0, tr["loss"], tr["psnr"], va["loss"], va["psnr"])
        _log_line(target_dir, f"epoch 0 (初期状態) val loss {va['loss']:.5f} psnr {va['psnr']:.2f}")

    for ep in range(state["epoch"] + 1, epochs + 1):
        t0 = time.time()
        tr = epoch(model, train_loader, optimizer, position, f"{hparams['arch']} s{seed} ep{ep}")
        va = epoch(model, val_loader, None, position, "val")
        state["epoch"], state["step"] = ep, state["step"] + iters
        state["elapsed_sec"] += time.time() - t0
        lr = optimizer.param_groups[0]["lr"]
        logger(ep, state["step"], lr, state["elapsed_sec"], tr["loss"], tr["psnr"], va["loss"], va["psnr"])
        if va["psnr"] >= max(logger["val_psnr"][1:]):
            torch.save(model.state_dict(), target_dir / "best_model.pth")
        reason = None if state["lr_drop"] else should_drop_lr(logger["val_psnr"][1:], state["step"])
        if reason:
            for g in optimizer.param_groups:
                g["lr"] = LR_FINAL
            state["lr_drop"] = {"epoch": ep, "step": state["step"], "reason": reason}
            _log_line(target_dir, f"学習率を {LR_FINAL:g} に下げた（{reason}，step {state['step']}）")
        _save_checkpoint(ckpt_path, model, optimizer, state, logger.history)
        logger.save(target_dir / "log.json")
        _log_line(target_dir, f"epoch {ep}/{epochs} step {state['step']} lr {lr:.0e} | train loss {tr['loss']:.6f} "
                              f"psnr {tr['psnr']:.2f} | val loss {va['loss']:.6f} psnr {va['psnr']:.2f} | {time.time() - t0:.0f}s")

    torch.save(model.state_dict(), target_dir / "final_model.pth")
    json.dump({"step": state["step"], "epochs": epochs, "lr_drop": state["lr_drop"], "elapsed_sec": state["elapsed_sec"],
               "final_val_psnr": logger["val_psnr"][-1], "best_val_psnr": max(logger["val_psnr"][1:])},
              open(target_dir / "finished.json", "w"), indent=2)
    _log_line(target_dir, "学習終了")


def _run(job):
    """並列実行用：1 条件を学習する．

    Args:
        job (tuple): (arch, lr, batch_size, seed, epochs, iters_per_epoch, root, position)．
    Returns:
        str: 保存先．
    """
    arch, lr, bs, seed, epochs, iters, root, position = job
    target = run_dir(arch, lr, bs, seed, root)
    train(target, MODEL_CLASSES[arch], load_dataloader, epochs, bs, seed,
          {"arch": arch, "lr": lr, "iters_per_epoch": iters}, position)
    return str(target)


def main(argv=None):
    """全条件（構造 × 学習率 × batch size × seed）を学習する．"""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--archs", nargs="+", default=SEARCH_SPACE["arch"], choices=ARCHS)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--parallel", type=int, default=3)
    p.add_argument("--trial", type=int, default=0, help="試走：1 エポックの更新数（保存先は outputs/.../trial）")
    args = p.parse_args(argv)
    epochs, iters, root = (EPOCHS, ITERS_PER_EPOCH, OUTPUT_ROOT) if not args.trial else (2, args.trial, OUTPUT_ROOT / "trial")
    jobs = []
    for arch, lr, bs, seed in itertools.product(args.archs, SEARCH_SPACE["lr"], SEARCH_SPACE["batch_size"], args.seeds):
        if (run_dir(arch, lr, bs, seed, root) / "finished.json").exists():
            print(f"[skip] 学習済み: {run_dir(arch, lr, bs, seed, root)}")
            continue
        jobs.append((arch, lr, bs, seed, epochs, iters, root, len(jobs) % max(args.parallel, 1)))
    run_parallel(jobs, args.parallel)


def run_parallel(jobs, parallel):
    """条件を最大 parallel 個のプロセスで並列に学習する．

    DataLoader のワーカを子プロセスとして作るため，Pool（daemon プロセス）ではなく Process を用いる．

    Args:
        jobs (list[tuple]): _run に渡す条件．
        parallel (int): 同時に実行するプロセス数．
    Returns:
        None
    """
    ctx = mp.get_context("spawn")
    pending, running = list(jobs), []
    while pending or running:
        while pending and len(running) < parallel:
            proc = ctx.Process(target=_run, args=(pending.pop(0),))
            proc.start()
            running.append(proc)
        time.sleep(10)
        for proc in [q for q in running if not q.is_alive()]:
            running.remove(proc)
            print(f"[done] pid {proc.pid} exit {proc.exitcode}", flush=True)


if __name__ == "__main__":
    main()
