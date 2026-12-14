"""order_018：パターン数 D̃ を大きく増やした VP-CAE（Theis 構造）の学習と評価．

ex003 の AE（Theis 構造，1,000,000 更新）と VP-CAE の手順（V の学習，BCD，固定長の符号）をそのまま用い，
D̃ だけを 384〜3072 に増やす．ex003 のプログラムは import して使い，変更しない．

サブコマンド:
    check : D̃ = 192，seed 0 を実行し，ex003 の結果と一致することを確かめる．
    run   : D̃ = 384，768，1536，3072 の V を学習し，Kodak24 と検証パッチで評価する．

使い方（プロジェクトのルートから）:
    .venv_pytorch/bin/python programs/ex0031_kodak_vpcae_theis_large_dt/large_dt.py check
    .venv_pytorch/bin/python programs/ex0031_kodak_vpcae_theis_large_dt/large_dt.py run
"""

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EX003_DIR = PROJECT_ROOT / "programs" / "ex003_kodak_vpcae_theis"
sys.path.insert(0, str(EX003_DIR))

import vpcae as v3  # noqa: E402  ex003 の VP-CAE（learn，bcd_encode など）
from common import OUTPUT_ROOT as EX003_OUT, set_precision  # noqa: E402
from data import latent_to_rows, load_kodak, rows_to_latent, to_tensor, valid_patches  # noqa: E402
from model import round_image  # noqa: E402

EXP_NAME = "ex0031_kodak_vpcae_theis_large_dt"
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / EXP_NAME
ARCH = "theis"
DTS = [384, 768, 1536, 3072]
CHECK_DT = 192
CHECK_TOL_REL_ERR = 1e-6   # ex003 との一致の判定：学習特徴量の相対誤差の差
CHECK_TOL_PSNR = 0.01      # ex003 との一致の判定：Kodak24 の PSNR の平均の差 [dB]
METRIC_PROCS = 12


def rel_err_centered(z_rows, z_hat_rows, mu):
    """平均を引いた特徴量に対する近似の相対誤差 ‖z − ẑ‖² / ‖z − μ‖² を計算する．

    Args:
        z_rows (torch.Tensor): 特徴量 (N, D)．
        z_hat_rows (torch.Tensor): 近似 (N, D)．
        mu (torch.Tensor): チャネル平均 (D,)．
    Returns:
        float: 相対誤差．
    """
    num = (z_rows - z_hat_rows).double().pow(2).sum()
    den = (z_rows - mu).double().pow(2).sum()
    return float(num / den)


@torch.no_grad()
def code_image(ae, P, img):
    """1 枚の画像を符号化し，ビット列のファイルに書いて読み戻し，復号する（ex003 の code_image に相対誤差を追加）．

    Args:
        ae (torch.nn.Module): AE（GPU 上）．
        P (dict): v3.learn の戻り値（V，mu，tol）．
        img (np.ndarray): (H,W,3) uint8．
    Returns:
        dict: rec（(H,W,3) uint8），bpp，rel_err，time_encoder，time_bcd，time_decoder，sweeps．
    """
    dev = next(ae.parameters()).device
    x, (h, w) = to_tensor(img)
    x = x.to(dev)
    v3.sync(); t0 = time.perf_counter()
    z = ae.encode(x)
    v3.sync(); t1 = time.perf_counter()
    rows = latent_to_rows(z)
    A, st = v3.bcd_encode(rows, P)
    v3.sync(); t2 = time.perf_counter()
    path = Path(f"/tmp/ex0031_bits_{os.getpid()}.bin")
    nbytes = v3.write_bits(A, path)
    A_dec = v3.read_bits(path, tuple(A.shape)).to(dev)
    path.unlink()
    if not torch.equal(A_dec, A):
        raise RuntimeError("読み戻した符号が一致しない")
    z_hat_rows = v3.reconstruct_rows(A_dec, P)
    v3.sync(); t3 = time.perf_counter()
    x_hat = ae.decode(rows_to_latent(z_hat_rows, z.shape))
    v3.sync(); t4 = time.perf_counter()
    return {"rec": round_image(x_hat[..., :h, :w]), "bpp": nbytes * 8 / (h * w),
            "rel_err": rel_err_centered(rows, z_hat_rows, P["mu"]), "time_encoder": t1 - t0,
            "time_bcd": t2 - t1, "time_decoder": t4 - t3, "sweeps": st["sweeps"]}


def evaluate_kodak(ae, P, images, out_dir, pool):
    """Kodak24 を符号化・復号して指標を計算し，復元画像と per_image.csv を保存する．

    Args:
        ae (torch.nn.Module): AE．
        P (dict): v3.learn の戻り値．
        images (list[tuple[str, np.ndarray]]): (画像名, 画像)．
        out_dir (Path): 保存先．
        pool (multiprocessing.Pool): 指標計算用のプロセスプール．
    Returns:
        pd.DataFrame: 画像ごとの結果．
    """
    (out_dir / "recon").mkdir(parents=True, exist_ok=True)
    code_image(ae, P, images[0][1])  # GPU を温める（時間計測から除く）
    rows, recs = [], []
    for name, img in tqdm(images, leave=False, desc=f"Kodak D̃={P['V'].shape[1]}"):
        r = code_image(ae, P, img)
        Image.fromarray(r["rec"]).save(out_dir / "recon" / f"{name}.png")
        recs.append((img, r.pop("rec")))
        rows.append({"image": name, **r})
    for row, m in zip(rows, pool.map(v3._metrics_job, recs)):
        row.update(m)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "per_image.csv", index=False)
    return df


@torch.no_grad()
def valid_rel_err(ae, P, patches, batch=50):
    """検証パッチの特徴量の相対誤差（過学習の確認用）を計算する．

    Args:
        ae (torch.nn.Module): AE．
        P (dict): v3.learn の戻り値．
        patches (torch.Tensor): (P,3,128,128)，0〜255．
        batch (int): バッチサイズ．
    Returns:
        float: 検証パッチ全体の相対誤差．
    """
    dev = next(ae.parameters()).device
    num, den = 0.0, 0.0
    for s in range(0, len(patches), batch):
        rows = latent_to_rows(ae.encode(patches[s:s + batch].to(dev)))
        A, _ = v3.bcd_encode(rows, P)
        num += float((rows - v3.reconstruct_rows(A, P)).double().pow(2).sum())
        den += float((rows - P["mu"]).double().pow(2).sum())
    return num / den


def summarize_history(hist, last=10):
    """交互最適化の履歴から，終了時に目的関数がまだ下がっていたかを要約する．

    Args:
        hist (dict): learn_patterns の履歴．
        last (int): 末尾の反復数．
    Returns:
        dict: last_rel_decrease（末尾 last 回での目的関数の相対減少），max_sweeps（BCD の最大走査回数）．
    """
    objs = [it["objective"] for it in hist["iters"]]
    k = min(last, len(objs) - 1)
    dec = (objs[-k - 1] - objs[-1]) / abs(objs[-k - 1]) if k > 0 else float("nan")
    return {"last_rel_decrease": dec, "last_window": k, "max_sweeps": max(it["sweeps"] for it in hist["iters"])}


def run_one(ae, Z, dt, seed, choice, kodak, pool, patches, out):
    """1 条件（D̃，seed）の V を学習し，評価する．

    Args:
        ae (torch.nn.Module): AE．
        Z (torch.Tensor): 学習特徴量 (N, D)．
        dt (int): D̃．
        seed (int): seed．
        choice (dict): ex003 の予備実験の設定（c，center）．
        kodak (list): Kodak24．
        pool (multiprocessing.Pool): 指標計算用．
        patches (torch.Tensor): 検証パッチ．
        out (Path): 保存先．
    Returns:
        dict: 要約（summary.json と同じ内容）．
    """
    if (out / "summary.json").exists():
        return json.load(open(out / "summary.json"))
    out.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()
    P = v3.learn(Z, dt, choice["c"], choice["center"], seed, desc=f"{ARCH} s{seed} D̃={dt}")
    vram_learn = torch.cuda.max_memory_allocated() / 2 ** 30
    torch.save({"V": P["V"].cpu(), "mu": P["mu"].cpu(), "tol": P["tol"], "s": P["s"]}, out / "patterns.pt")
    json.dump(P["history"], open(out / "history.json", "w"), indent=1)
    t0 = time.time()
    df = evaluate_kodak(ae, P, kodak, out / "kodak", pool)
    t_eval = time.time() - t0
    summary = {"arch": ARCH, "seed": seed, "dt": dt, "bpp": dt / 64, "c": choice["c"], "center": choice["center"],
               "n_train": int(Z.shape[0]), "infer_seed": v3.INFER_SEED,
               **{k: P[k] for k in ("train_rel_err", "used_patterns", "iterations", "stop_reason", "time_sec", "s", "tol")},
               **summarize_history(P["history"]), "vram_learn_gib": vram_learn, "time_kodak_eval_sec": t_eval,
               "valid_patch_psnr": v3.patch_psnr(ae, P, patches), "valid_patch_rel_err": valid_rel_err(ae, P, patches),
               "kodak": df.drop(columns="image").median().to_dict()
               | df[["psnr", "ssim", "msssim", "bpp", "rel_err"]].mean().add_suffix("_mean").to_dict()}
    json.dump(summary, open(out / "summary.json", "w"), indent=2)
    print(f"[D̃={dt} s{seed}] train rel {P['train_rel_err']:.5f} | Kodak PSNR {summary['kodak']['psnr_mean']:.2f} | "
          f"iters {P['iterations']} ({P['stop_reason']}) | learn {P['time_sec']:.0f}s | VRAM {vram_learn:.2f} GiB",
          flush=True)
    return summary


def check(device, ae, Z, choice, kodak, pool, patches):
    """D̃ = 192，seed 0 を実行し，ex003 の結果と一致するかを確かめる．

    Args:
        device (str): 計算デバイス．
        ae, Z, choice, kodak, pool, patches: run_one を参照．
    Returns:
        bool: 一致すれば True．
    """
    ours = run_one(ae, Z, CHECK_DT, 0, choice, kodak, pool, patches, OUTPUT_ROOT / "check_dt192" / "0")
    ref = json.load(open(EX003_OUT / f"vpcae_{ARCH}" / f"Dt{CHECK_DT}" / "0" / "summary.json"))
    diff = {"train_rel_err": abs(ours["train_rel_err"] - ref["train_rel_err"]),
            "kodak_psnr_mean": abs(ours["kodak"]["psnr_mean"] - ref["kodak"]["psnr_mean"]),
            "valid_patch_psnr": abs(ours["valid_patch_psnr"] - ref["valid_patch_psnr"]),
            "iterations": ours["iterations"] - ref["iterations"]}
    ok = diff["train_rel_err"] < CHECK_TOL_REL_ERR and diff["kodak_psnr_mean"] < CHECK_TOL_PSNR
    json.dump({"ok": ok, "diff": diff, "ours": {k: ours[k] for k in ("train_rel_err", "iterations", "valid_patch_psnr")},
               "ref": {k: ref[k] for k in ("train_rel_err", "iterations", "valid_patch_psnr")}},
              open(OUTPUT_ROOT / "check_dt192" / "check.json", "w"), indent=2)
    print(json.dumps({"ok": ok, "diff": diff}, indent=2), flush=True)
    return ok


def main(argv=None):
    """サブコマンドを実行する．"""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["check", "run"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--dts", nargs="+", type=int, default=DTS)
    args = p.parse_args(argv)
    set_precision(False)
    device = "cuda"
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    choice, patches, kodak = v3.load_choice(), valid_patches(), load_kodak()
    with mp.get_context("fork").Pool(METRIC_PROCS) as pool:
        for seed in args.seeds:
            ae = v3.load_trained_ae(ARCH, seed, device)
            Z = v3.features_for(ae, f"{ARCH}_seed{seed}", device)
            if args.command == "check":
                sys.exit(0 if check(device, ae, Z, choice, kodak, pool, patches) else 2)
            for dt in args.dts:
                run_one(ae, Z, dt, seed, choice, kodak, pool, patches, OUTPUT_ROOT / f"vpcae_{ARCH}" / f"Dt{dt}" / str(seed))


if __name__ == "__main__":
    main()
