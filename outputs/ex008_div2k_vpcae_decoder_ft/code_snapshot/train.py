"""order_030：VP-CAE の Decoder の追加学習（2 bpp，seed 0）．

実験条件:
    モデル   : Encoder は ex003 の AE（seed 0），V は ex007 の D̃ = 128（seed 0，μ なし）に固定．Decoder は ex003 の AE から開始
    損失     : MSE（画素値 0〜1 換算，クリップ前の出力）
    最適化   : Adam，batch size 32，学習率 1e-4．検証 PSNR の停滞で 1 度だけ 1e-5 に下げる（ex007 と同じ規則）
    更新数   : 100,000（1 エポック 5,000 更新 × 20 エポック）．早期終了なし
    異常の判定: ex007 と同じ（有限でない損失，検証 PSNR が 3 エポック続けて 0 エポック目より低い）
保存先: outputs/ex008_div2k_vpcae_decoder_ft/decoder_ft/Dt128_lr0.0001_bs32/0/
中断後は同じコマンドで checkpoint.pth から再開する．finished.json または failed.json がある条件は飛ばす．

実行例:
    .venv_pytorch/bin/python programs/ex008_div2k_vpcae_decoder_ft/train.py --trial 500
    .venv_pytorch/bin/python programs/ex008_div2k_vpcae_decoder_ft/train.py
"""

import argparse
import itertools
import json
import os
import platform
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ft_common import OUTPUT_ROOT, d3, set_precision, t3, tr7  # noqa: E402
from model import DecoderFTVPCAE, load_model  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".ai", "ai-dev-kit", "src"))
from machine_learning_utils import ResultLogger, set_seed  # noqa: E402

# order_030：探索空間と seed
SEARCH_SPACE = {"dt": [128], "lr": [1e-4], "batch_size": [32]}
SEEDS = [0]
EPOCHS = 20
ITERS_PER_EPOCH = 5000
LR_FINAL = t3.LR_FINAL  # 1e-5

# ex003 の学習ループの関数（ex007 と同じ）
loss_func, metrics_func, iteration, epoch = t3.loss_func, t3.metrics_func, t3.iteration, t3.epoch


def run_dir(dt, lr, batch_size, seed, root=OUTPUT_ROOT):
    """学習結果の保存先を返す．

    Args:
        dt (int): D̃．
        lr (float): 学習率．
        batch_size (int): ミニバッチサイズ．
        seed (int): seed．
        root (Path): 保存先の根．
    Returns:
        Path: {root}/decoder_ft/Dt{dt}_lr{lr}_bs{batch_size}/{seed}/．
    """
    return Path(root) / "decoder_ft" / f"Dt{dt}_lr{lr:g}_bs{batch_size}" / str(seed)


def _write_config(target_dir, hparams, seed, epochs, batch_size):
    """学習条件を config.json に保存する．

    Args:
        target_dir (Path): 保存先．
        hparams (dict): {"dt", "lr", "iters_per_epoch"}．
        seed (int): seed．
        epochs (int): エポック数．
        batch_size (int): ミニバッチサイズ．
    Returns:
        None
    """
    dt = hparams["dt"]
    json.dump({"hparams": hparams, "seed": seed, "epochs": epochs, "batch_size": batch_size, "bpp": dt / 64,
               "max_updates": epochs * hparams["iters_per_epoch"], "trained": "decoder only",
               "encoder": f"ex003 ae_theis seed {seed} (fixed)", "decoder_init": f"ex003 ae_theis seed {seed}",
               "V": f"ex007 vpcae/Dt{dt}/{seed}/patterns.pt (fixed, no mu)", "code": "BCD in forward (same as evaluation)",
               "optimizer": "Adam", "lr_final": LR_FINAL,
               "lr_rule": {"window_epochs": t3.PLATEAU_WINDOW, "min_gain_db": t3.PLATEAU_MIN_GAIN},
               "early_stopping": None, "loss": "MSE on [0,1] scale, unclipped output", "tf32": "decoder only",
               "torch": torch.__version__, "python": platform.python_version(),
               "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None},
              open(Path(target_dir) / "config.json", "w"), indent=2)


def _initial_epoch(model, loaders, logger, lr, target_dir):
    """0 エポック目（追加学習の前）の損失と PSNR を記録する．

    Args:
        model (nn.Module): モデル．
        loaders (tuple[DataLoader, DataLoader]): 学習用，検証用．
        logger (ResultLogger): 履歴．
        lr (float): 学習率．
        target_dir (Path): 保存先．
    Returns:
        None
    """
    tr, va = (epoch(model, loader, None, 0, "init") for loader in loaders)
    logger(0, 0, lr, 0.0, tr["loss"], tr["psnr"], va["loss"], va["psnr"])
    logger.save(target_dir / "log.json")
    t3._log_line(target_dir, f"epoch 0 (追加学習の前) train psnr {tr['psnr']:.2f} | val loss {va['loss']:.6f} psnr {va['psnr']:.2f}")


def _maybe_drop_lr(optimizer, logger, state, target_dir):
    """検証 PSNR が停滞していれば学習率を 1 度だけ下げる．

    Args:
        optimizer (torch.optim.Optimizer): Adam．
        logger (ResultLogger): 履歴．
        state (dict): 通算の状態（lr_drop を更新する）．
        target_dir (Path): 保存先．
    Returns:
        None
    """
    reason = None if state["lr_drop"] else t3.should_drop_lr(logger["val_psnr"][1:], state["step"])
    if not reason:
        return
    for g in optimizer.param_groups:
        g["lr"] = LR_FINAL
    state["lr_drop"] = {"epoch": state["epoch"], "step": state["step"], "reason": reason}
    t3._log_line(target_dir, f"学習率を {LR_FINAL:g} に下げた（{reason}，step {state['step']}）")


def train(target_dir, ModelClass, load_dataloader, epochs, batch_size, seed=0, hparams=None):
    """Decoder を追加学習する．チェックポイントがあれば再開する．

    Args:
        target_dir (Path): 保存先．
        ModelClass (type): DecoderFTVPCAE．
        load_dataloader (callable): (seed, batch_size, samples_per_epoch) を受け取り DataLoader の組を返す関数．
        epochs (int): エポック数．
        batch_size (int): ミニバッチサイズ．
        seed (int): seed．
        hparams (dict): {"dt", "lr", "iters_per_epoch"}．
    Returns:
        None
    """
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    set_precision(True)
    iters = hparams["iters_per_epoch"]
    loaders = load_dataloader(seed, batch_size, samples_per_epoch=batch_size * iters)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(ModelClass, seed=seed, dt=hparams["dt"]).to(device)
    optimizer = torch.optim.Adam(model.decoder_parameters(), lr=hparams["lr"])
    logger = ResultLogger()
    logger.set_names(*t3.LOG_NAMES)
    state = {"epoch": 0, "step": 0, "elapsed_sec": 0.0, "lr_drop": None}
    ckpt_path = target_dir / "checkpoint.pth"
    _write_config(target_dir, hparams, seed, epochs, batch_size)
    if ckpt_path.exists():
        state = tr7._resume(ckpt_path, model, optimizer, logger, device, target_dir)
    else:
        _initial_epoch(model, loaders, logger, hparams["lr"], target_dir)

    for ep in range(state["epoch"] + 1, epochs + 1):
        t0 = time.time()
        tr = epoch(model, loaders[0], optimizer, 0, f"ep{ep}")
        va = epoch(model, loaders[1], None, 0, "val")
        state["epoch"], state["step"] = ep, state["step"] + iters
        state["elapsed_sec"] += time.time() - t0
        lr = optimizer.param_groups[0]["lr"]
        logger(ep, state["step"], lr, state["elapsed_sec"], tr["loss"], tr["psnr"], va["loss"], va["psnr"])
        logger.save(target_dir / "log.json")
        failure = tr7.check_failure(logger.history)
        if failure:
            json.dump({"epoch": ep, "reason": failure}, open(target_dir / "failed.json", "w"), indent=2, ensure_ascii=False)
            t3._log_line(target_dir, f"学習の失敗と判定して停止: {failure}")
            return
        if va["psnr"] >= max(logger["val_psnr"][1:]):
            torch.save(model.state_dict(), target_dir / "best_model.pth")
        _maybe_drop_lr(optimizer, logger, state, target_dir)
        t3._save_checkpoint(ckpt_path, model, optimizer, state, logger.history)
        t3._log_line(target_dir, f"epoch {ep}/{epochs} step {state['step']} lr {lr:.0e} | train loss {tr['loss']:.6f} "
                                 f"psnr {tr['psnr']:.2f} | val loss {va['loss']:.6f} psnr {va['psnr']:.2f} | {time.time() - t0:.0f}s")

    torch.save(model.state_dict(), target_dir / "final_model.pth")
    json.dump({"step": state["step"], "epochs": epochs, "lr_drop": state["lr_drop"], "elapsed_sec": state["elapsed_sec"],
               "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None,
               "final_val_psnr": logger["val_psnr"][-1], "best_val_psnr": max(logger["val_psnr"][1:])},
              open(target_dir / "finished.json", "w"), indent=2)
    t3._log_line(target_dir, "学習終了")


def main(argv=None):
    """全条件を順に学習する．"""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dts", nargs="+", type=int, default=SEARCH_SPACE["dt"])
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--trial", type=int, default=0, help="試走：1 エポックの更新数（2 エポック．保存先は outputs/.../trial）")
    args = p.parse_args(argv)
    epochs, iters, root = (2, args.trial, OUTPUT_ROOT / "trial") if args.trial else (EPOCHS, ITERS_PER_EPOCH, OUTPUT_ROOT)
    for dt, lr, bs, seed in itertools.product(args.dts, SEARCH_SPACE["lr"], SEARCH_SPACE["batch_size"], args.seeds):
        d = run_dir(dt, lr, bs, seed, root)
        if (d / "finished.json").exists() or (d / "failed.json").exists():
            print(f"[skip] 学習済みまたは失敗: {d}")
            continue
        train(d, DecoderFTVPCAE, d3.load_dataloader, epochs, bs, seed, {"dt": dt, "lr": lr, "iters_per_epoch": iters})


if __name__ == "__main__":
    main()
