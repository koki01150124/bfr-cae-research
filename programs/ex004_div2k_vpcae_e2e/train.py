"""order_019：BCD を順伝播に含む VP-CAE の End-to-End 学習（D̃ = 128，ランダムな初期値から）．

実験条件（order_019 の「実験計画」4 章）:
    モデル   : model.VPCAE（Theis 構造，D = 96，D̃ = 128，z ≈ V a，μ なし）．Encoder，Decoder，V を同時に学習する．
    損失     : L = MSE(x, x̂)（画素値 0〜1 換算，クリップ前）+ β ‖z − sg(V a)‖² / ‖sg(z)‖²（ミニバッチ全体の比）．β = 0.25．
    最適化   : Adam（β，ε は既定値），学習率 1e-4，batch size 32，勾配のクリップなし．Encoder，Decoder，V に同じ学習率．
    学習率   : ex003 と同じ規則で 1 度だけ 1e-5 に下げる（直近 10 エポックで検証 PSNR の最高値の更新幅が 0.05 dB 未満，
               遅くとも 160,000 更新）．
    更新数   : 200,000（1 エポック = 5,000 更新 × 40 エポック）
    V の初期値: 学習開始時の Encoder で最初のミニバッチを符号化した特徴量からランダムに選んだ D̃ 本 × 2/D̃．
    数値精度 : ネットワークは TF32 を有効にする（ex003 の AE の学習と同じ）．BCD は FP32．
    0 エポック目の学習データの評価は，BCD に時間がかかるため最初の 50 ミニバッチだけで行う．
保存先: outputs/ex004_div2k_vpcae_e2e/e2e/Dt{D̃}_beta{β}_lr{lr}_bs{bs}/{seed}/
    config.json，log.json（エポックごとの学習・検証の指標），checkpoint.pth（再開用：モデル（V を含む），Adam の状態，乱数状態），
    best_model.pth，final_model.pth，finished.json，train.log
中断後は同じコマンドで checkpoint.pth から再開する．finished.json がある条件は飛ばす．

実行例（プロジェクトのルートから）:
    .venv_pytorch/bin/python programs/ex004_div2k_vpcae_e2e/train.py --trial 500   # 試走（保存先は outputs/.../trial）
    .venv_pytorch/bin/python programs/ex004_div2k_vpcae_e2e/train.py
"""

import argparse
import itertools
import json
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
from data import load_dataloader  # noqa: E402
from ext import PROJECT_ROOT, pt, set_precision  # noqa: E402
from machine_learning_utils import ResultLogger  # noqa: E402
from model import LATENT_CHANNELS, VPCAE, load_model  # noqa: E402

EXP_NAME = "ex004_div2k_vpcae_e2e"
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / EXP_NAME

# order_019：探索空間と seed（D̃ = 128 のみ，β = 0.25 のみ）
SEARCH_SPACE = {"dt": [128], "beta": [0.25], "lr": [1e-4], "batch_size": [32]}
SEEDS = [0]
EPOCHS = 40
ITERS_PER_EPOCH = 5000
LR_FINAL = 1e-5
PLATEAU_WINDOW = 10      # エポック
PLATEAU_MIN_GAIN = 0.05  # dB
LR_DROP_DEADLINE = 160_000
INIT_TRAIN_BATCHES = 50
METRIC_KEYS = ["loss", "mse", "psnr", "rel_err", "rel_err_c", "z_norm", "sweeps", "ones", "time_bcd", "time_net"]
LOG_NAMES = (["epoch", "step", "lr", "elapsed_sec"] + [f"train_{k}" for k in METRIC_KEYS] + ["train_used"]
             + [f"val_{k}" for k in METRIC_KEYS] + ["val_used", "v_norm_min", "v_norm_mean", "v_norm_max"])


def run_dir(dt, beta, lr, batch_size, seed, root=OUTPUT_ROOT):
    """学習結果の保存先を返す．

    Returns:
        Path: {root}/e2e/Dt{dt}_beta{beta}_lr{lr}_bs{batch_size}/{seed}/．
    """
    return Path(root) / "e2e" / f"Dt{dt}_beta{beta:g}_lr{lr:g}_bs{batch_size}" / str(seed)


def rel_err(outputs):
    """近似の相対誤差 ‖z − V a‖² / ‖z‖²（ミニバッチ全体の比）を計算する．

    Args:
        outputs (dict): VPCAE.forward の出力．
    Returns:
        torch.Tensor: スカラー．z には勾配が流れ，V a には流れない．
    """
    z = outputs["z"]
    return (z - outputs["z_q"].detach()).pow(2).sum() / z.detach().pow(2).sum().clamp_min(1e-12)


def loss_func(outputs, teacher_signals, beta):
    """損失 MSE + β × 相対誤差を計算する．

    Args:
        outputs (dict): VPCAE.forward の出力（x_hat (B,3,H,W)，z，z_q）．
        teacher_signals (torch.Tensor): 原画像 (B,3,H,W)，0〜255．
        beta (float): 第 2 項の重み β．
    Returns:
        torch.Tensor: 1 データあたりの損失（スカラー）．
    """
    mse = (((outputs["x_hat"] - teacher_signals) / 255.0) ** 2).mean()
    return mse + beta * rel_err(outputs)


@torch.no_grad()
def metrics_func(outputs, teacher_signals):
    """評価指標を計算する．

    Args:
        outputs (dict): VPCAE.forward の出力．
        teacher_signals (torch.Tensor): 原画像 (B,3,H,W)，0〜255．
    Returns:
        dict[str, float]: mse（クリップ前，0〜1 換算），psnr（0〜255 にクリップした画像ごとの PSNR の平均），
            rel_err，rel_err_c（記録用：ミニバッチ内の平均を引いた特徴量に対する相対誤差 ‖z − V a‖² / ‖z − z̄‖²．
            損失には用いない），z_norm（位置ごとの ‖z‖ の平均），sweeps（BCD の走査回数），ones（a の 1 の割合）．
    """
    x_hat = outputs["x_hat"].detach()
    mse_img = ((x_hat.clamp(0, 255) - teacher_signals) ** 2).flatten(1).mean(1).clamp_min(1e-10)
    z = outputs["z"].detach()
    zc = z - z.mean(dim=(0, 2, 3), keepdim=True)
    return {"mse": (((x_hat - teacher_signals) / 255.0) ** 2).mean().item(),
            "psnr": (10 * torch.log10(255.0 ** 2 / mse_img)).mean().item(),
            "rel_err": rel_err(outputs).item(),
            "rel_err_c": ((z - outputs["z_q"].detach()).pow(2).sum() / zc.pow(2).sum().clamp_min(1e-12)).item(),
            "z_norm": z.pow(2).sum(dim=1).sqrt().mean().item(),
            "sweeps": float(outputs["bcd"]["sweeps"]),
            "ones": outputs["A"].mean().item()}


def iteration(model, inputs, teacher_signals, optimizer=None, beta=0.25):
    """1 ミニバッチを学習または検証する．

    Args:
        model (VPCAE): モデル．
        inputs (torch.Tensor): 入力画像 (B,3,128,128)，0〜255．
        teacher_signals (torch.Tensor): 教師信号（入力と同一）．
        optimizer (torch.optim.Optimizer | None): None なら検証（勾配を計算しない）．
        beta (float): 損失の第 2 項の重み．
    Returns:
        tuple[dict[str, float], torch.Tensor]: 指標（loss，mse，psnr，rel_err，z_norm，sweeps，ones，time_bcd，time_net），
            使われたパターンの印 (D̃,)（bool）．
    """
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.set_grad_enabled(optimizer is not None):
        outputs = model(inputs)
        loss = loss_func(outputs, teacher_signals, beta)
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    torch.cuda.synchronize()
    t_all = time.perf_counter() - t0
    res = {"loss": loss.item(), **metrics_func(outputs, teacher_signals),
           "time_bcd": outputs["bcd"]["time"], "time_net": t_all - outputs["bcd"]["time"]}
    return res, outputs["A"].sum(dim=0) > 0


def epoch(model, dataloader, optimizer=None, beta=0.25, max_batches=None, desc=""):
    """1 つの DataLoader の全データ（max_batches があればその数まで）を学習または検証する．

    Args:
        model (VPCAE): モデル．
        dataloader (DataLoader): (inputs, teacher_signals) を返す DataLoader．
        optimizer (torch.optim.Optimizer | None): None なら検証．
        beta (float): 損失の第 2 項の重み．
        max_batches (int | None): 処理するミニバッチの上限．
        desc (str): tqdm の表示名．
    Returns:
        dict[str, float]: 1 データあたりの平均（METRIC_KEYS）と used（使われたパターン数）．
    """
    model.train(optimizer is not None)
    device = next(model.parameters()).device
    total, n, used = {}, 0, None
    bar = tqdm(dataloader, leave=False, desc=desc, mininterval=10, total=max_batches or len(dataloader))
    for i, (inputs, teacher) in enumerate(bar):
        if max_batches is not None and i >= max_batches:
            break
        inputs, teacher = inputs.to(device, non_blocking=True), teacher.to(device, non_blocking=True)
        res, u = iteration(model, inputs, teacher, optimizer, beta)
        used = u if used is None else used | u
        b = inputs.shape[0]
        for k, v in res.items():
            total[k] = total.get(k, 0.0) + v * b
        n += b
        bar.set_postfix({k: f"{total[k] / n:.4g}" for k in ("loss", "psnr", "rel_err", "time_bcd")})
    bar.close()
    return {**{k: v / n for k, v in total.items()}, "used": int(used.sum().item())}


def should_drop_lr(val_psnr, step):
    """学習率を 1e-5 に下げるかを判定する（ex003 と同じ規則，期限は 160,000 更新）．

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
    """
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {text}"
    print(line, flush=True)
    with open(Path(target_dir) / "train.log", "a") as f:
        f.write(line + "\n")


def _save_checkpoint(path, model, optimizer, state, history):
    """再開用のチェックポイントを保存する（書き込み途中の破損を防ぐため一時ファイル経由）．

    Args:
        path (Path): 保存先．
        model (VPCAE): モデル（V を含む）．
        optimizer (torch.optim.Optimizer): Adam．
        state (dict): 通算の状態（epoch，step，lr_drop など）．
        history (dict): ResultLogger の履歴．
    """
    tmp = Path(str(path) + ".tmp")
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "state": state, "logger": history,
                "rng": {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all(),
                        "numpy": np.random.get_state()}}, tmp)
    os.replace(tmp, path)


def _v_norms(model):
    """V の列のノルムの最小，平均，最大を返す．

    Args:
        model (VPCAE): モデル．
    Returns:
        tuple[float, float, float]: 最小，平均，最大．
    """
    n = model.V.detach().pow(2).sum(dim=0).sqrt()
    return n.min().item(), n.mean().item(), n.max().item()


def _log_row(logger, ep, state, lr, tr, va, model):
    """1 エポック分の値を logger に記録する．

    Args:
        logger (ResultLogger): ロガー．
        ep (int): エポック．
        state (dict): 通算の状態．
        lr (float): 学習率．
        tr (dict): 学習データの指標．
        va (dict): 検証データの指標．
        model (VPCAE): モデル．
    """
    logger(ep, state["step"], lr, state["elapsed_sec"], *[tr[k] for k in METRIC_KEYS], tr["used"],
           *[va[k] for k in METRIC_KEYS], va["used"], *_v_norms(model))


def _setup(target_dir, hparams, epochs, batch_size, seed):
    """モデル，最適化手法，DataLoader，ロガーを用意し，設定を config.json に保存する．

    Args:
        target_dir (Path): 保存先．
        hparams (dict): {"dt", "beta", "lr", "iters_per_epoch", "max_sweeps"}．
        epochs (int): エポック数．
        batch_size (int): ミニバッチサイズ．
        seed (int): 乱数シード．
    Returns:
        tuple: (model, optimizer, train_loader, val_loader, logger)．
    """
    iters = hparams["iters_per_epoch"]
    train_loader, val_loader = load_dataloader(seed, batch_size, samples_per_epoch=batch_size * iters)
    model = load_model(VPCAE, seed=seed, latent_channels=LATENT_CHANNELS, num_patterns=hparams["dt"],
                       max_sweeps=hparams["max_sweeps"]).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=hparams["lr"])
    logger = ResultLogger()
    logger.set_names(*LOG_NAMES)
    json.dump({"hparams": hparams, "seed": seed, "epochs": epochs, "batch_size": batch_size,
               "max_updates": epochs * iters, "latent_channels": LATENT_CHANNELS, "optimizer": "Adam",
               "grad_clip": None, "lr_final": LR_FINAL,
               "lr_rule": {"window_epochs": PLATEAU_WINDOW, "min_gain_db": PLATEAU_MIN_GAIN, "deadline": LR_DROP_DEADLINE},
               "loss": "MSE on [0,1] scale (unclipped) + beta * ||z - sg(Va)||^2 / ||sg(z)||^2",
               "formulation": "z ~ V a (no channel mean), BCD in forward (no grad), STE to z",
               "bcd": {"a_init": "bernoulli", "seed": 0, "lambda": 0.0, "tol": f"{pt.TOL_REL} * mean ||z||^2 of minibatch"},
               "v_init": "random D~ rows of first-minibatch features x 2/D~", "tf32_network": True, "tf32_bcd": False,
               "dataset": "DIV2K train 800 (max side 1536, theis-cae), val: DIV2K valid 200 fixed patches (seed 0)",
               "torch": torch.__version__, "python": platform.python_version(), "gpu": torch.cuda.get_device_name(0)},
              open(target_dir / "config.json", "w"), indent=2)
    return model, optimizer, train_loader, val_loader, logger


def _resume_or_init(target_dir, model, optimizer, logger, train_loader, val_loader, hparams, seed):
    """チェックポイントがあれば再開し，なければ V を初期化して 0 エポック目を評価する．

    Args:
        target_dir (Path): 保存先．
        model (VPCAE): モデル．
        optimizer (torch.optim.Optimizer): Adam．
        logger (ResultLogger): ロガー．
        train_loader, val_loader (DataLoader): DataLoader．
        hparams (dict): ハイパーパラメータ．
        seed (int): 乱数シード．
    Returns:
        dict: 通算の状態（epoch，step，elapsed_sec，lr_drop）．
    """
    ckpt_path = target_dir / "checkpoint.pth"
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cuda", weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        logger.history = ckpt["logger"]
        torch.set_rng_state(ckpt["rng"]["torch"].cpu())
        torch.cuda.set_rng_state_all([s.cpu() for s in ckpt["rng"]["cuda"]])
        np.random.set_state(ckpt["rng"]["numpy"])
        _log_line(target_dir, f"再開: epoch {ckpt['state']['epoch']}, step {ckpt['state']['step']}")
        return ckpt["state"]
    first, _ = next(iter(train_loader))
    model.init_patterns(first.cuda(), seed)
    tr = epoch(model, train_loader, None, hparams["beta"], INIT_TRAIN_BATCHES, "init train")
    va = epoch(model, val_loader, None, hparams["beta"], None, "init val")
    state = {"epoch": 0, "step": 0, "elapsed_sec": 0.0, "lr_drop": None}
    _log_row(logger, 0, state, hparams["lr"], tr, va, model)
    _log_line(target_dir, f"epoch 0（初期状態）val psnr {va['psnr']:.2f} rel_err {va['rel_err']:.4f} rel_c {va['rel_err_c']:.4f} "
                          f"z_norm {va['z_norm']:.3f} | BCD {tr['time_bcd']:.3f}s net {tr['time_net']:.3f}s / 更新")
    return state


def train(target_dir, hparams, epochs, batch_size, seed=0):
    """VP-CAE を End-to-End で学習する．チェックポイントがあれば再開する．

    Args:
        target_dir (Path): 保存先．
        hparams (dict): {"dt", "beta", "lr", "iters_per_epoch", "max_sweeps"}．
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
    state = _resume_or_init(target_dir, model, optimizer, logger, train_loader, val_loader, hparams, seed)
    iters, ckpt_path = hparams["iters_per_epoch"], target_dir / "checkpoint.pth"

    for ep in range(state["epoch"] + 1, epochs + 1):
        t0 = time.time()
        tr = epoch(model, train_loader, optimizer, hparams["beta"], None, f"Dt{hparams['dt']} ep{ep}")
        va = epoch(model, val_loader, None, hparams["beta"], None, "val")
        state["epoch"], state["step"] = ep, state["step"] + iters
        state["elapsed_sec"] += time.time() - t0
        lr = optimizer.param_groups[0]["lr"]
        _log_row(logger, ep, state, lr, tr, va, model)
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
        vmin, vmean, vmax = _v_norms(model)
        _log_line(target_dir, f"epoch {ep}/{epochs} step {state['step']} lr {lr:.0e} | train loss {tr['loss']:.5f} "
                              f"psnr {tr['psnr']:.2f} rel {tr['rel_err']:.4f} | val psnr {va['psnr']:.2f} "
                              f"rel {va['rel_err']:.4f} rel_c {va['rel_err_c']:.4f} z {va['z_norm']:.3f} used {va['used']} | "
                              f"‖v‖ {vmin:.3f}/{vmean:.3f}/{vmax:.3f} | sweeps {tr['sweeps']:.1f} | "
                              f"BCD {tr['time_bcd']:.3f}s net {tr['time_net']:.3f}s | {time.time() - t0:.0f}s")

    torch.save(model.state_dict(), target_dir / "final_model.pth")
    json.dump({"step": state["step"], "epochs": epochs, "lr_drop": state["lr_drop"], "elapsed_sec": state["elapsed_sec"],
               "final_val_psnr": logger["val_psnr"][-1], "best_val_psnr": max(logger["val_psnr"][1:])},
              open(target_dir / "finished.json", "w"), indent=2)
    _log_line(target_dir, "学習終了")


def main(argv=None):
    """全条件（D̃ × β × 学習率 × batch size × seed）を順に学習する．"""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--max-sweeps", type=int, default=pt.MAX_SWEEPS)
    p.add_argument("--trial", type=int, default=0, help="試走：1 エポックの更新数（1 エポックだけ実行，保存先は outputs/.../trial）")
    args = p.parse_args(argv)
    epochs, iters, root = (EPOCHS, ITERS_PER_EPOCH, OUTPUT_ROOT) if not args.trial else (1, args.trial, OUTPUT_ROOT / "trial")
    for dt, beta, lr, bs, seed in itertools.product(SEARCH_SPACE["dt"], SEARCH_SPACE["beta"], SEARCH_SPACE["lr"],
                                                    SEARCH_SPACE["batch_size"], args.seeds):
        target = run_dir(dt, beta, lr, bs, seed, root)
        if (target / "finished.json").exists():
            print(f"[skip] 学習済み: {target}")
            continue
        train(target, {"dt": dt, "beta": beta, "lr": lr, "iters_per_epoch": iters, "max_sweeps": args.max_sweeps},
              epochs, bs, seed)


if __name__ == "__main__":
    main()
