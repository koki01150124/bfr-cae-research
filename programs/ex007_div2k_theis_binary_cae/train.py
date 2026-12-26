"""order_022：Theis 構造の二値 CAE（C = 128，64，32，16．2，1，0.5，0.25 bpp）の学習．

実験条件（order_022 の「実験計画」．ex003 の AE と同じ）:
    損失     : MSE（画素値を 0〜1 に換算した全画素の平均）．クリップ前の出力で計算する．二値化の逆伝播は STE．
    最適化   : Adam（β，ε は既定値），batch size 32，勾配のクリップなし
    学習率   : 1e-4 で開始し，1 度だけ 1e-5 に下げる．エポックごとの検証 PSNR について，直近 10 エポックで
               最高値の更新幅が 0.05 dB 未満になった時点で下げる．800,000 更新までに条件を満たさなければ 800,000 更新で下げる．
    更新数   : 1,000,000（1 エポック = 5,000 更新 × 200 エポック）．早期終了はしない．
    seed     : 0，1，2（パラメータの初期値とデータの順序）
    数値精度 : TF32
    異常の判定: 学習・検証の損失が NaN か無限大，または検証 PSNR が 0 エポック目より低い状態が 3 エポック続いたら，
               学習を止めて failed.json に理由を書く（学習の失敗への対処であり，早期終了ではない）．
    評価に用いる重み: final_model.pth（1,000,000 更新時点．ex003 の AE と同じ）．best_model.pth は記録用．
学習ループの関数（iteration，epoch，loss_func，metrics_func，should_drop_lr）は ex003 の train.py のものをそのまま用いる．
保存先: outputs/ex007_div2k_theis_binary_cae/binary_cae/C{C}_lr0.0001_bs32/{seed}/
    config.json，log.json，checkpoint.pth（再開用），best_model.pth，final_model.pth，finished.json，train.log
中断後は同じコマンドで checkpoint.pth から再開する．finished.json または failed.json がある条件は飛ばす．
条件は C の大きい順（2 bpp から）に並べ，並列数 3 では 1 つの C の 3 seed を同時に学習する．

実行例:
    .venv_pytorch/bin/python programs/ex007_div2k_theis_binary_cae/train.py --parallel 3
    .venv_pytorch/bin/python programs/ex007_div2k_theis_binary_cae/train.py --trial 500 --channels 128 --seeds 0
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

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ext import OUTPUT_ROOT, d3, set_precision, t3  # noqa: E402
from model import LATENT_CHANNELS, TheisBinaryCAE, load_model  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".ai", "ai-dev-kit", "src"))
from machine_learning_utils import ResultLogger  # noqa: E402

# order_022：探索空間と seed
SEARCH_SPACE = {"latent_channels": LATENT_CHANNELS, "lr": [1e-4], "batch_size": [32]}
SEEDS = [0, 1, 2]
EPOCHS = t3.EPOCHS                    # 200
ITERS_PER_EPOCH = t3.ITERS_PER_EPOCH  # 5,000
LR_FINAL = t3.LR_FINAL                # 1e-5
FAIL_PATIENCE = 3                     # 検証 PSNR が 0 エポック目より低い状態が続くエポック数の上限
LOG_NAMES = t3.LOG_NAMES

# ex003 の学習ループの関数（同じ処理で学習するため，そのまま用いる）
loss_func, metrics_func, iteration, epoch = t3.loss_func, t3.metrics_func, t3.iteration, t3.epoch


def run_dir(latent_channels, lr, batch_size, seed, root=OUTPUT_ROOT):
    """学習結果の保存先を返す．

    Args:
        latent_channels (int): C．
        lr (float): 学習率．
        batch_size (int): ミニバッチサイズ．
        seed (int): 乱数シード．
        root (Path): 保存先の根．
    Returns:
        Path: {root}/binary_cae/C{C}_lr{lr}_bs{batch_size}/{seed}/．
    """
    return Path(root) / "binary_cae" / f"C{latent_channels}_lr{lr:g}_bs{batch_size}" / str(seed)


def check_failure(history):
    """学習の失敗を判定する．

    Args:
        history (dict[str, list]): ResultLogger の履歴（エポック 0 を含む）．
    Returns:
        str | None: 失敗の理由．失敗でなければ None．
    """
    losses = [history["train_loss"][-1], history["val_loss"][-1]]
    if not all(math.isfinite(v) for v in losses):
        return f"損失が有限でない（train {losses[0]}，val {losses[1]}）"
    v0, recent = history["val_psnr"][0], history["val_psnr"][1:][-FAIL_PATIENCE:]
    if len(recent) == FAIL_PATIENCE and all(v < v0 for v in recent):
        return f"検証 PSNR が {FAIL_PATIENCE} エポック続けて 0 エポック目（{v0:.2f} dB）より低い（{recent}）"
    return None


def _write_config(target_dir, hparams, seed, epochs, batch_size):
    """学習条件を config.json に保存する．

    Args:
        target_dir (Path): 保存先．
        hparams (dict): {"latent_channels", "lr", "iters_per_epoch"}．
        seed (int): 乱数シード．
        epochs (int): エポック数．
        batch_size (int): ミニバッチサイズ．
    Returns:
        None
    """
    c = hparams["latent_channels"]
    json.dump({"hparams": hparams, "seed": seed, "epochs": epochs, "batch_size": batch_size,
               "max_updates": epochs * hparams["iters_per_epoch"], "latent_channels": c, "bits_per_position": c,
               "bpp": c / 64, "model": "TheisBinaryCAE (Theis encoder -> GroupNorm(1,C) -> Sigmoid -> binarize(>=0.5, STE) "
                                        "-> Theis decoder)",
               "optimizer": "Adam", "grad_clip": None, "lr_final": LR_FINAL,
               "lr_rule": {"window_epochs": t3.PLATEAU_WINDOW, "min_gain_db": t3.PLATEAU_MIN_GAIN,
                           "deadline": t3.LR_DROP_DEADLINE},
               "early_stopping": None, "failure_rule": {"nonfinite_loss": True, "val_below_epoch0_epochs": FAIL_PATIENCE},
               "loss": "MSE on [0,1] scale, unclipped output", "tf32": True,
               "dataset": "DIV2K train 800 (max side 1536, theis-cae), val: DIV2K valid 100 images x 2 fixed patches (seed 0)",
               "torch": torch.__version__, "python": platform.python_version(),
               "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None},
              open(Path(target_dir) / "config.json", "w"), indent=2)


def _resume(ckpt_path, model, optimizer, logger, device, target_dir):
    """チェックポイントから状態を戻す．

    Args:
        ckpt_path (Path): checkpoint.pth．
        model (torch.nn.Module): モデル．
        optimizer (torch.optim.Optimizer): Adam．
        logger (ResultLogger): 履歴を戻す先．
        device (torch.device): デバイス．
        target_dir (Path): 保存先（ログの出力先）．
    Returns:
        dict: 通算の状態（epoch，step，elapsed_sec，lr_drop）．
    """
    import numpy as np
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    logger.history = ckpt["logger"]
    torch.set_rng_state(ckpt["rng"]["torch"].cpu())
    torch.cuda.set_rng_state_all([s.cpu() for s in ckpt["rng"]["cuda"]])
    np.random.set_state(ckpt["rng"]["numpy"])
    state = ckpt["state"]
    t3._log_line(target_dir, f"再開: epoch {state['epoch']}, step {state['step']}, lr_drop {state['lr_drop']}")
    return state


def train(target_dir, ModelClass, load_dataloader, epochs, batch_size, seed=0, hparams=None, position=0):
    """二値 CAE を学習する．チェックポイントがあれば再開する．

    Args:
        target_dir (Path): 保存先．
        ModelClass (type): TheisBinaryCAE．
        load_dataloader (callable): (seed, batch_size, samples_per_epoch) を受け取り DataLoader の組を返す関数．
        epochs (int): エポック数．
        batch_size (int): ミニバッチサイズ．
        seed (int): 乱数シード．
        hparams (dict): {"latent_channels", "lr", "iters_per_epoch"}．
        position (int): tqdm の表示位置．
    Returns:
        None
    """
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    set_precision(True)
    iters = hparams["iters_per_epoch"]
    train_loader, val_loader = load_dataloader(seed, batch_size, samples_per_epoch=batch_size * iters)
    model = load_model(ModelClass, seed=seed, latent_channels=hparams["latent_channels"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=hparams["lr"])
    logger = ResultLogger()
    logger.set_names(*LOG_NAMES)
    state = {"epoch": 0, "step": 0, "elapsed_sec": 0.0, "lr_drop": None}
    ckpt_path = target_dir / "checkpoint.pth"
    _write_config(target_dir, hparams, seed, epochs, batch_size)
    tag = f"C{hparams['latent_channels']} s{seed}"

    if ckpt_path.exists():
        state = _resume(ckpt_path, model, optimizer, logger, device, target_dir)
    else:  # 0 エポック目（初期状態）の評価
        tr = epoch(model, train_loader, None, position, f"{tag} init train")
        va = epoch(model, val_loader, None, position, f"{tag} init val")
        logger(0, 0, hparams["lr"], 0.0, tr["loss"], tr["psnr"], va["loss"], va["psnr"])
        logger.save(target_dir / "log.json")
        t3._log_line(target_dir, f"epoch 0 (初期状態) val loss {va['loss']:.5f} psnr {va['psnr']:.2f}")

    for ep in range(state["epoch"] + 1, epochs + 1):
        t0 = time.time()
        tr = epoch(model, train_loader, optimizer, position, f"{tag} ep{ep}")
        va = epoch(model, val_loader, None, position, f"{tag} val")
        state["epoch"], state["step"] = ep, state["step"] + iters
        state["elapsed_sec"] += time.time() - t0
        lr = optimizer.param_groups[0]["lr"]
        logger(ep, state["step"], lr, state["elapsed_sec"], tr["loss"], tr["psnr"], va["loss"], va["psnr"])
        logger.save(target_dir / "log.json")
        failure = check_failure(logger.history)
        if failure:
            json.dump({"epoch": ep, "step": state["step"], "reason": failure}, open(target_dir / "failed.json", "w"),
                      indent=2, ensure_ascii=False)
            t3._log_line(target_dir, f"学習の失敗と判定して停止: {failure}")
            return
        if va["psnr"] >= max(logger["val_psnr"][1:]):
            torch.save(model.state_dict(), target_dir / "best_model.pth")
        reason = None if state["lr_drop"] else t3.should_drop_lr(logger["val_psnr"][1:], state["step"])
        if reason:
            for g in optimizer.param_groups:
                g["lr"] = LR_FINAL
            state["lr_drop"] = {"epoch": ep, "step": state["step"], "reason": reason}
            t3._log_line(target_dir, f"学習率を {LR_FINAL:g} に下げた（{reason}，step {state['step']}）")
        t3._save_checkpoint(ckpt_path, model, optimizer, state, logger.history)
        t3._log_line(target_dir, f"epoch {ep}/{epochs} step {state['step']} lr {lr:.0e} | train loss {tr['loss']:.6f} "
                                 f"psnr {tr['psnr']:.2f} | val loss {va['loss']:.6f} psnr {va['psnr']:.2f} | "
                                 f"{time.time() - t0:.0f}s")

    torch.save(model.state_dict(), target_dir / "final_model.pth")
    json.dump({"step": state["step"], "epochs": epochs, "lr_drop": state["lr_drop"], "elapsed_sec": state["elapsed_sec"],
               "final_val_psnr": logger["val_psnr"][-1], "best_val_psnr": max(logger["val_psnr"][1:])},
              open(target_dir / "finished.json", "w"), indent=2)
    t3._log_line(target_dir, "学習終了")


def _run(job):
    """並列実行用：1 条件を学習する．

    Args:
        job (tuple): (latent_channels, lr, batch_size, seed, epochs, iters_per_epoch, root, position)．
    Returns:
        None
    """
    c, lr, bs, seed, epochs, iters, root, position = job
    train(run_dir(c, lr, bs, seed, root), TheisBinaryCAE, d3.load_dataloader, epochs, bs, seed,
          {"latent_channels": c, "lr": lr, "iters_per_epoch": iters}, position)


def run_parallel(jobs, parallel):
    """条件を最大 parallel 個のプロセスで並列に学習する（DataLoader のワーカを作るため Process を用いる）．

    Args:
        jobs (list[tuple]): _run に渡す条件（先頭から順に起動する）．
        parallel (int): 同時に実行するプロセス数．
    Returns:
        None
    """
    ctx = mp.get_context("spawn")
    pending, running = list(jobs), []
    while pending or running:
        while pending and len(running) < parallel:
            job = pending.pop(0)
            proc = ctx.Process(target=_run, args=(job,))
            proc.start()
            running.append(proc)
            print(f"[start] C{job[0]} seed {job[3]} pid {proc.pid}", flush=True)
        time.sleep(10)
        for proc in [q for q in running if not q.is_alive()]:
            running.remove(proc)
            print(f"[done] pid {proc.pid} exit {proc.exitcode}", flush=True)


def main(argv=None):
    """全条件（C × 学習率 × batch size × seed）を学習する．"""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--channels", nargs="+", type=int, default=SEARCH_SPACE["latent_channels"])
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--parallel", type=int, default=3)
    p.add_argument("--trial", type=int, default=0, help="試走：1 エポックの更新数（2 エポック．保存先は outputs/.../trial）")
    args = p.parse_args(argv)
    epochs, iters, root = (EPOCHS, ITERS_PER_EPOCH, OUTPUT_ROOT) if not args.trial else (2, args.trial, OUTPUT_ROOT / "trial")
    jobs = []
    for c, lr, bs, seed in itertools.product(args.channels, SEARCH_SPACE["lr"], SEARCH_SPACE["batch_size"], args.seeds):
        d = run_dir(c, lr, bs, seed, root)
        if (d / "finished.json").exists() or (d / "failed.json").exists():
            print(f"[skip] 学習済みまたは失敗: {d}")
            continue
        jobs.append((c, lr, bs, seed, epochs, iters, root, len(jobs) % max(args.parallel, 1)))
    run_parallel(jobs, args.parallel)


if __name__ == "__main__":
    main()
