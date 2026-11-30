"""order_013：通常 AE（比較対象 A）と二値 CAE（比較対象 B）の学習．

両手法でデータ前処理，データ順序（seed），更新回数，optimizer，scheduler，チェックポイントの選択基準を揃える．
    損失     : 画像の MSE（全画素平均）
    最適化   : Adam（lr 1e-4），勾配クリップ（最大ノルム 1.0），ReduceLROnPlateau（factor 0.3，patience 3，検証 MSE）
    データ   : DIV2K 公式 Train 800 枚（1 エポックに各画像 1 パッチ，128×128，左右・上下反転．ex001 と同一）
    検証     : DIV2K 公式 Validation 100 枚（中央を 8 の倍数に切り出し，バッチ 1．ex001 と同一）
    評価用重み: 100 エポック目（checkpoint_epoch100.pth）．best_model.pth（検証 MSE 最小）は記録用に保存する．

出力: outputs/ex002_div2k_ae_binary_pattern/{method}/lr{lr}_bs{B}/{seed}/
    config.json，log.json，last_checkpoint.pth，checkpoint_epoch{NNN}.pth，best_model.pth

実行例:
    .venv_pytorch/bin/python programs/ex002_div2k_ae_binary_pattern/train.py --parallel 2
"""

import argparse
import itertools
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".ai", "ai-dev-kit", "src"))
from data import load_dataloader  # noqa: E402
from machine_learning_utils import ResultLogger  # noqa: E402
from model import SimpleAE, count_parameters, load_model  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "ex002_div2k_ae_binary_pattern"

# order_013：比較する手法（通常 AE と二値 CAE）．構造・学習条件は共通で，Encoder の出力層のみ異なる．
METHODS = {"ae": {"mode": "real"}, "cae": {"mode": "binary"}}
SEARCH_SPACE = {"method": ["ae", "cae"], "lr": [1e-4], "batch_size": [32]}
SEEDS = [0]
EPOCHS = 100
SAVE_EPOCHS = (100,)
BASE_HP = {
    "grad_clip": 1.0, "scheduler_factor": 0.3, "scheduler_patience": 3,
    "data": {"data_source": "div2k", "patch_size": 128, "val_crop": None, "num_workers": 8,
             "train_limit": None, "val_limit": None, "div2k_train_dir": None, "div2k_valid_dir": None},
}
LOG_KEYS = ["loss", "psnr", "latent_mean", "latent_std", "latent_sqnorm"]


def psnr_from_mse(mse):
    """画素値域 [0,1] の PSNR（ex001 と同一の定義．mse は 1e-10 で下限処理）．

    Args:
        mse (torch.Tensor): 画像ごとの MSE．形状 (B,)．
    Returns:
        torch.Tensor: PSNR [dB]．形状 (B,)．
    """
    return 10.0 * torch.log10(1.0 / mse.clamp_min(1e-10))


def per_image_mse(a, b):
    """画像ごとの MSE を計算する．

    Args:
        a (torch.Tensor): 形状 (B,3,H,W)．
        b (torch.Tensor): 形状 (B,3,H,W)．
    Returns:
        torch.Tensor: 形状 (B,)．
    """
    return (a - b).pow(2).mean(dim=(1, 2, 3))


def loss_func(outputs, teacher_signals):
    """画像の MSE（全画素平均．ミニバッチ内の画像サイズが等しいため 1 データあたりの平均と一致する）．

    Args:
        outputs (torch.Tensor): 復元画像．形状 (B,3,H,W)．
        teacher_signals (torch.Tensor): 原画像．形状 (B,3,H,W)．
    Returns:
        torch.Tensor: スカラーの損失．
    """
    return F.mse_loss(outputs, teacher_signals)


def metrics_func(outputs, teacher_signals, z):
    """復元画質と潜在の統計量をミニバッチ平均で計算する．

    Args:
        outputs (torch.Tensor): 復元画像．形状 (B,3,H,W)．
        teacher_signals (torch.Tensor): 原画像．形状 (B,3,H,W)．
        z (torch.Tensor): 潜在．形状 (B,D,h,w)．
    Returns:
        dict[str, float]: psnr（画像ごとの PSNR の平均），latent_mean，latent_std（全要素），
            latent_sqnorm（空間位置ごとの ‖z_n‖² の平均．二値 CAE では 1 の個数の平均）．
    """
    return {
        "psnr": psnr_from_mse(per_image_mse(outputs, teacher_signals)).mean().item(),
        "latent_mean": z.mean().item(),
        "latent_std": z.std().item(),
        "latent_sqnorm": z.pow(2).sum(dim=1).mean().item(),
    }


def iteration(model, inputs, teacher_signals, optimizer=None, grad_clip=1.0):
    """1 つのミニバッチを学習または検証する．

    Args:
        model (nn.Module): SimpleAE．
        inputs (torch.Tensor): 入力画像．形状 (B,3,H,W)．
        teacher_signals (torch.Tensor): 原画像（inputs と同一）．形状 (B,3,H,W)．
        optimizer (torch.optim.Optimizer | None): None なら検証（勾配計算なし）．
        grad_clip (float): 勾配クリップの最大ノルム．
    Returns:
        dict[str, float]: loss と metrics_func の指標．
    """
    outputs, z = model(inputs)
    loss = loss_func(outputs, teacher_signals)
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()
    return {"loss": loss.item(), **metrics_func(outputs.detach(), teacher_signals, z.detach())}


def epoch(model, dataloader, optimizer=None, grad_clip=1.0):
    """1 つのデータローダの全データを学習または検証する．

    Args:
        model (nn.Module): SimpleAE．
        dataloader (DataLoader): 各バッチは画像 (B,3,H,W)．
        optimizer (torch.optim.Optimizer | None): None なら検証．
        grad_clip (float): 勾配クリップの最大ノルム．
    Returns:
        dict[str, float]: 1 データ（画像）あたりの平均値．
    """
    device = next(model.parameters()).device
    model.train(optimizer is not None)
    totals, count = {}, 0
    bar = tqdm(dataloader, leave=False, desc="train" if optimizer is not None else "val")
    for x in bar:
        x = x.to(device, non_blocking=True)
        values = iteration(model, x, x, optimizer, grad_clip)
        n = x.shape[0]
        for k, v in values.items():
            totals[k] = totals.get(k, 0.0) + v * n
        count += n
        bar.set_postfix(loss=f"{totals['loss'] / count:.5f}", psnr=f"{totals['psnr'] / count:.2f}")
    return {k: v / count for k, v in totals.items()}


def git_info():
    """実行時の Git コミットと，programs/ tests/ 配下の未コミット変更の一覧を返す．

    Returns:
        dict: {"commit": str | None, "dirty_files": list[str]}．
    """
    def run(*args):
        return subprocess.run(["git", "-C", str(PROJECT_ROOT), *args], capture_output=True, text=True).stdout
    return {"commit": run("rev-parse", "HEAD").strip() or None,
            "dirty_files": [line[3:] for line in run("status", "--porcelain", "--", "programs", "tests").splitlines()]}


def _log_names():
    """log.json の指標名を返す．"""
    return ["epoch", "lr", "time_sec"] + [f"train_{k}" for k in LOG_KEYS] + [f"val_{k}" for k in LOG_KEYS]


def _log_row(ep, lr, elapsed, train_res, val_res):
    """log.json の 1 行を返す．"""
    return [ep, lr, elapsed] + [train_res[k] for k in LOG_KEYS] + [val_res[k] for k in LOG_KEYS]


def _save_checkpoint(path, model, optimizer, scheduler, ep, best, train_loader):
    """重み・最適化手法・スケジューラ・best の情報・乱数状態（DataLoader のシャッフル用を含む）を保存する．"""
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "epoch": ep, "best": best,
                "torch_rng": torch.get_rng_state(), "loader_rng": train_loader.generator.get_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}, path)


def _restore(ckpt_path, model, optimizer, scheduler, train_loader):
    """last_checkpoint.pth から学習状態を復元する．

    Returns:
        tuple[int, dict]: 再開するエポック，best の情報．
    """
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    torch.set_rng_state(ckpt["torch_rng"])
    if ckpt["cuda_rng"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(ckpt["cuda_rng"])
    train_loader.generator.set_state(ckpt["loader_rng"])  # 永続ワーカー内の拡張の乱数は復元できない（ex001 と同じ制約）
    return ckpt["epoch"] + 1, ckpt["best"]


def train(target_dir, ModelClass, load_dataloader, epochs, batch_size, seed=0, hp=None):
    """モデルを学習し，ログと重みを target_dir に保存する．

    既に epochs 以上学習済みならスキップし，未満なら last_checkpoint.pth から再開する．

    Args:
        target_dir (str | Path): 保存先．
        ModelClass (type[nn.Module]): SimpleAE．
        load_dataloader (Callable): load_dataloader(seed, batch_size, cfg) -> (train, val)．
        epochs (int): 総エポック数．
        batch_size (int): ミニバッチサイズ．
        seed (int): 乱数シード（初期値，データ順序，データ拡張）．
        hp (dict): method，mode，lr，grad_clip，scheduler_factor，scheduler_patience，data，save_epochs．
    Returns:
        None
    """
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    log_path, ckpt_path = target_dir / "log.json", target_dir / "last_checkpoint.pth"
    if ckpt_path.exists() and torch.load(ckpt_path, weights_only=False)["epoch"] >= epochs:
        print(f"[skip] 学習済み: {target_dir}")
        return

    train_loader, val_loader = load_dataloader(seed, batch_size, hp["data"])
    model = load_model(ModelClass, seed=seed, mode=hp["mode"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=hp["lr"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=hp["scheduler_factor"], patience=hp["scheduler_patience"])
    with open(target_dir / "config.json", "w") as f:
        json.dump({**hp, "epochs": epochs, "batch_size": batch_size, "seed": seed, "device": device,
                   "num_parameters": count_parameters(model), "torch": torch.__version__, "git": git_info(),
                   "steps_per_epoch": len(train_loader), "num_train_images": len(train_loader.dataset),
                   "num_valid_images": len(val_loader.dataset), "loss": "画像の MSE（全画素平均）",
                   "eval_checkpoint": f"checkpoint_epoch{epochs:03d}.pth"}, f, indent=4, ensure_ascii=False)

    if ckpt_path.exists():
        start, best = _restore(ckpt_path, model, optimizer, scheduler, train_loader)
        logger = ResultLogger(str(log_path))
        logger.history = {k: v[:start] for k, v in logger.history.items()}
        print(f"[resume] epoch {start - 1} から再開: {target_dir}")
    else:
        logger = ResultLogger()
        logger.set_names(*_log_names())
        with torch.no_grad():  # 0 エポック目（学習前）の評価
            train_res = epoch(model, train_loader, None, hp["grad_clip"])
            val_res = epoch(model, val_loader, None, hp["grad_clip"])
        logger(*_log_row(0, hp["lr"], 0.0, train_res, val_res))
        start, best = 1, {"loss": val_res["loss"], "epoch": 0}
        torch.save(model.state_dict(), target_dir / "best_model.pth")

    for ep in range(start, epochs + 1):
        t0 = time.time()
        train_res = epoch(model, train_loader, optimizer, hp["grad_clip"])
        with torch.no_grad():
            val_res = epoch(model, val_loader, None, hp["grad_clip"])
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_res["loss"])
        logger(*_log_row(ep, lr, time.time() - t0, train_res, val_res))
        print(f"[{hp['method']} s{seed}] epoch {ep:03d}/{epochs} | train loss {train_res['loss']:.6f} "
              f"PSNR {train_res['psnr']:.2f} | val loss {val_res['loss']:.6f} PSNR {val_res['psnr']:.2f} | "
              f"lr {lr:.2e} | {time.time() - t0:.1f} s", flush=True)
        if val_res["loss"] < best["loss"]:
            best = {"loss": val_res["loss"], "epoch": ep}
            torch.save(model.state_dict(), target_dir / "best_model.pth")
        _save_checkpoint(ckpt_path, model, optimizer, scheduler, ep, best, train_loader)
        if ep in hp.get("save_epochs", ()):
            torch.save(torch.load(ckpt_path, weights_only=False), target_dir / f"checkpoint_epoch{ep:03d}.pth")
        logger.save(str(log_path))


def run_dir(method, lr, batch_size, seed, root=OUTPUT_ROOT):
    """run の保存先を返す．

    Returns:
        Path: {root}/{method}/lr{lr:g}_bs{batch_size}/{seed}．
    """
    return Path(root) / method / f"lr{lr:g}_bs{batch_size}" / str(seed)


def _run_job(job):
    """1 条件を学習する（ProcessPoolExecutor から呼ぶ）．

    Args:
        job (tuple): (method, lr, batch_size, seed, epochs, root, data_override)．
    Returns:
        str: 保存先．
    """
    method, lr, batch_size, seed, epochs, root, data_override = job
    hp = {**BASE_HP, **METHODS[method], "method": method, "lr": lr, "save_epochs": list(SAVE_EPOCHS),
          "data": {**BASE_HP["data"], **data_override}}
    target = run_dir(method, lr, batch_size, seed, root)
    print(f"===== {method}（mode={hp['mode']}）| lr={lr:g} | bs={batch_size} | seed={seed} | epochs={epochs} =====",
          flush=True)
    train(target, SimpleAE, load_dataloader, epochs, batch_size, seed, hp)
    return str(target)


def parse_args(argv=None):
    """コマンドライン引数を解析する．"""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--methods", nargs="+", default=SEARCH_SPACE["method"])
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--parallel", type=int, default=1)
    p.add_argument("--output-root", default=str(OUTPUT_ROOT))
    p.add_argument("--smoke", action="store_true", help="合成画像・少数エポックで動作確認する")
    return p.parse_args(argv)


def main(argv=None):
    """SEARCH_SPACE と seed の全組み合わせを学習する．"""
    args = parse_args(argv)
    data_override = {"data_source": "synthetic", "train_limit": 64, "val_limit": 4, "num_workers": 0} \
        if args.smoke else {}
    jobs = [(m, lr, bs, s, args.epochs, args.output_root, data_override)
            for m, lr, bs, s in itertools.product(args.methods, SEARCH_SPACE["lr"], SEARCH_SPACE["batch_size"],
                                                  args.seeds)]
    if args.parallel <= 1:
        for job in jobs:
            _run_job(job)
        return
    ctx = torch.multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.parallel, mp_context=ctx) as ex:
        for done in ex.map(_run_job, jobs):
            print(f"[done] {done}", flush=True)


if __name__ == "__main__":
    main()
