"""order_016：VP-CAE のパターンの学習と評価（予備実験，設定の確認，本実験）．

記法: 特徴量 z ∈ ℝ^D（D = 96）を z ≈ V a + μ で近似する．V ∈ ℝ^{D×D̃}，a ∈ {0,1}^{D̃}．
    μ はチャネル平均を引く設定（center）では学習特徴量の平均，引かない設定では 0．送受信側で共有するため送信しない．
    V の学習と BCD は ex002 の patterns.py（learn_patterns，encode）をそのまま用いる（λ' = 0，上限は交互最適化 100 回，BCD 100 走査）．
    V の初期値: 学習特徴量からランダムに選んだ D̃ 本 × c．a の初期値: 学習，推論とも Bernoulli(0.5)．
    推論の初期値の乱数は画像によらず INFER_SEED に固定する（同じ画像からは常に同じ符号が得られる）．
符号: a を行（空間位置）優先で np.packbits したバイト列をファイルに書き，読み戻して復号する．ヘッダは書かない．
    bpp = ファイルのバイト数 × 8 / (H × W) = D̃ / 64．
数値精度: 特徴量の抽出，V の学習，BCD，評価は FP32（TF32 無効）．

サブコマンド:
    prelim : 再現 CAE（α = 0.01，96 ch）の Encoder / Decoder で V の設定（c，center）を決める予備実験（Step 2）
    check  : 学習した AE（seed 0）の D̃ = 64 で，予備実験の設定が妥当かを確認する（Step 4 の最初）
    run    : 学習した AE で V を学習し，検証パッチ，Kodak24，DIV2K Validation で評価する（Step 4）
保存先: outputs/ex003_kodak_vpcae_theis/{prelim, features, vpcae_{arch}/Dt{D̃}/{seed}/}

実行例:
    .venv_pytorch/bin/python programs/ex003_kodak_vpcae_theis/vpcae.py prelim
    .venv_pytorch/bin/python programs/ex003_kodak_vpcae_theis/vpcae.py check
    .venv_pytorch/bin/python programs/ex003_kodak_vpcae_theis/vpcae.py run --archs theis 3layer --seeds 0 1 2
"""

import argparse
import itertools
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUTPUT_ROOT, THEIS_OUT, ex002, set_precision, theis  # noqa: E402
from data import (feature_patches, latent_to_rows, load_kodak, load_valid_images, rows_to_latent, to_tensor,  # noqa: E402
                  valid_patches)
from model import MODEL_CLASSES, load_cae_as_ae, load_model, round_image  # noqa: E402
from train import run_dir  # noqa: E402

DTS = [16, 24, 32, 48, 64, 96, 128, 160, 192]
N_TRAIN = 100_000
INFER_SEED = 0
PRELIM_DTS = [32, 64, 128]
PRELIM_SETTINGS = [(c, center) for c in ("1/8", "2/Dt") for center in (False, True)]
CHECK_DT = 64
CHECK_MARGIN_DB = 0.1
CAE_PRELIM_WEIGHT = THEIS_OUT / "CAE" / "0.01_96" / "0" / "final_model.pth"
METRIC_PROCS = 12


def v_scale(c, dt):
    """V の初期値の倍率 c を数値にする．

    Args:
        c (str): "1/8" または "2/Dt"．
        dt (int): パターン数 D̃．
    Returns:
        float: 倍率．
    """
    return 0.125 if c == "1/8" else 2.0 / dt


@torch.no_grad()
def encode_rows(ae, x, batch=64):
    """画像（またはパッチ）を Encoder で特徴量の行列にする．

    Args:
        ae (torch.nn.Module): AE．
        x (torch.Tensor): 形状 (P,3,H,W)，0〜255（CPU）．
        batch (int): バッチサイズ．
    Returns:
        torch.Tensor: 形状 (P*(H/8)*(W/8), D)（GPU）．
    """
    dev = next(ae.parameters()).device
    return torch.cat([latent_to_rows(ae.encode(x[s:s + batch].to(dev))) for s in range(0, len(x), batch)])


def extract_features(ae, seed=0):
    """学習特徴量を作る（DIV2K Train 0001〜0700 から 1 枚 1 パッチ，並べ替えた先頭 N_TRAIN 本）．

    Args:
        ae (torch.nn.Module): AE（GPU 上）．
        seed (int): 切り出し位置と並べ替えの乱数シード（ex002 と同じく 0）．
    Returns:
        torch.Tensor: 形状 (N_TRAIN, D)（GPU）．
    """
    patches, _ = feature_patches(seed)
    Z = encode_rows(ae, patches)
    perm = torch.randperm(Z.shape[0], generator=torch.Generator().manual_seed(seed)).to(Z.device)
    return Z[perm][:N_TRAIN].contiguous()


def learn(Z, dt, c, center, seed, desc=""):
    """V を学習する．

    Args:
        Z (torch.Tensor): 学習特徴量 (N, D)．
        dt (int): パターン数 D̃．
        c (str): V の初期値の倍率（"1/8" または "2/Dt"）．
        center (bool): チャネル平均 μ を引いてから近似するか．
        seed (int): V と A の初期値の乱数シード．
        desc (str): 進捗表示の名前．
    Returns:
        dict: V (D, D̃)，mu (D,)，tol，s，history，time_sec．
    """
    pt = ex002("patterns")
    mu = Z.mean(dim=0) if center else torch.zeros(Z.shape[1], device=Z.device)
    Zc = Z - mu
    s = Zc.double().pow(2).sum(dim=1).mean().item()
    tol = pt.TOL_REL * s
    t0 = time.time()
    V, A, hist = pt.learn_patterns(Zc, dt, 0.0, tol, seed, "bernoulli", v_scale(c, dt), desc=desc)
    final = pt.objective(Zc, V, A, 0.0)
    return {"V": V, "mu": mu, "tol": tol, "s": s, "history": hist, "time_sec": time.time() - t0,
            "train_rel_err": final["rel_err"], "used_patterns": int((A.sum(dim=0) > 0).sum().item()),
            "iterations": len(hist["iters"]), "stop_reason": hist["stop_reason"]}


def bcd_encode(rows, P):
    """特徴量を BCD で符号 a にする．

    Args:
        rows (torch.Tensor): 特徴量 (N, D)．
        P (dict): learn の戻り値（V，mu，tol）．
    Returns:
        tuple[torch.Tensor, dict]: a (N, D̃)（0 / 1 の float），BCD の統計．
    """
    return ex002("patterns").encode(rows - P["mu"], P["V"], 0.0, P["tol"], "bernoulli", INFER_SEED)


def reconstruct_rows(A, P):
    """符号から特徴量の近似 V a + μ を作る．

    Args:
        A (torch.Tensor): 符号 (N, D̃)．
        P (dict): learn の戻り値．
    Returns:
        torch.Tensor: 形状 (N, D)．
    """
    return A @ P["V"].T + P["mu"]


def write_bits(A, path):
    """符号を行（空間位置）優先でビット列にしてファイルに書く．

    Args:
        A (torch.Tensor): 符号 (N, D̃)，0 / 1．
        path (Path): 保存先．
    Returns:
        int: 書いたバイト数．
    """
    data = np.packbits(A.cpu().numpy().astype(bool).reshape(-1)).tobytes()
    Path(path).write_bytes(data)
    return len(data)


def read_bits(path, shape):
    """write_bits で書いた符号を読み戻す．

    Args:
        path (Path): ファイル．
        shape (tuple[int, int]): (N, D̃)．
    Returns:
        torch.Tensor: 符号 (N, D̃)，0 / 1 の float32．
    """
    bits = np.unpackbits(np.frombuffer(Path(path).read_bytes(), dtype=np.uint8))[:shape[0] * shape[1]]
    return torch.from_numpy(bits.reshape(shape).astype(np.float32))


@torch.no_grad()
def patch_psnr(ae, P, patches, batch=50):
    """検証パッチを VP-CAE（P が None なら AE 単体）で復元し，PSNR の平均を返す．

    Args:
        ae (torch.nn.Module): AE（GPU 上）．
        P (dict | None): learn の戻り値．None なら量子化しない．
        patches (torch.Tensor): (P,3,128,128)，0〜255．
        batch (int): バッチサイズ．
    Returns:
        float: 0〜255 にクリップし整数に丸めた復元画像の PSNR [dB] の平均．
    """
    dev = next(ae.parameters()).device
    vals = []
    for s in range(0, len(patches), batch):
        x = patches[s:s + batch].to(dev)
        z = ae.encode(x)
        if P is not None:
            A, _ = bcd_encode(latent_to_rows(z), P)
            z = rows_to_latent(reconstruct_rows(A, P), z.shape)
        x_hat = ae.decode(z).round().clamp(0, 255)
        mse = ((x_hat - x) ** 2).flatten(1).mean(1).clamp_min(1e-10)
        vals += (10 * torch.log10(255.0 ** 2 / mse)).tolist()
    return float(np.mean(vals))


def _metrics_job(args):
    """並列計算用：PSNR，SSIM，MS-SSIM を計算する（再現実装の metrics.py）．

    Args:
        args (tuple): (原画像 (H,W,3) uint8, 復元画像 (H,W,3) uint8)．
    Returns:
        dict[str, float]: psnr，ssim，msssim．
    """
    return theis("metrics").all_metrics(*args)


def sync():
    """GPU の処理の完了を待つ（時間計測用）．"""
    if torch.cuda.is_available():
        torch.cuda.synchronize()


@torch.no_grad()
def code_image(ae, P, img, bits_path=None):
    """1 枚の画像を符号化（Encoder，BCD，ファイル書き出し）し，読み戻して復号する．

    Args:
        ae (torch.nn.Module): AE（GPU 上）．
        P (dict): learn の戻り値．
        img (np.ndarray): (H,W,3) uint8．
        bits_path (Path | None): 符号の保存先．None なら一時的に書いて消す．
    Returns:
        dict: rec（(H,W,3) uint8），bpp，time_encoder，time_bcd，time_decoder，sweeps．
    """
    dev = next(ae.parameters()).device
    x, (h, w) = to_tensor(img)
    x = x.to(dev)
    sync(); t0 = time.perf_counter()
    z = ae.encode(x)
    sync(); t1 = time.perf_counter()
    A, st = bcd_encode(latent_to_rows(z), P)
    sync(); t2 = time.perf_counter()
    path = Path(bits_path) if bits_path else Path(f"/tmp/ex003_bits_{os.getpid()}.bin")
    nbytes = write_bits(A, path)
    A_dec = read_bits(path, tuple(A.shape)).to(dev)
    if bits_path is None:
        path.unlink()
    if not torch.equal(A_dec, A):
        raise RuntimeError("読み戻した符号が一致しない")
    sync(); t3 = time.perf_counter()
    x_hat = ae.decode(rows_to_latent(reconstruct_rows(A_dec, P), z.shape))
    sync(); t4 = time.perf_counter()
    rec = round_image(x_hat[..., :h, :w])
    return {"rec": rec, "bpp": nbytes * 8 / (h * w), "bits_per_position": A.shape[1],
            "time_encoder": t1 - t0, "time_bcd": t2 - t1, "time_decoder": t4 - t3, "sweeps": st["sweeps"]}


def evaluate_images(ae, P, images, out_dir, save, pool):
    """画像群を符号化・復号して指標を計算する．

    Args:
        ae (torch.nn.Module): AE．
        P (dict): learn の戻り値．
        images (list[tuple[str, np.ndarray]]): (画像名, 画像)．
        out_dir (Path): 保存先（per_image.csv，save=True なら bits/ と recon/ も）．
        save (bool): 符号と復元画像を保存するか．
        pool (multiprocessing.Pool): 指標計算用のプロセスプール．
    Returns:
        pd.DataFrame: 画像ごとの結果．
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    if save:
        (out_dir / "bits").mkdir(exist_ok=True)
        (out_dir / "recon").mkdir(exist_ok=True)
    code_image(ae, P, images[0][1])  # GPU を温める（時間計測から除く）
    rows, recs = [], []
    for name, img in tqdm(images, leave=False, desc=out_dir.name):
        r = code_image(ae, P, img, out_dir / "bits" / f"{name}.bin" if save else None)
        if save:
            Image.fromarray(r["rec"]).save(out_dir / "recon" / f"{name}.png")
        recs.append((img, r.pop("rec")))
        rows.append({"image": name, **r})
    for row, m in zip(rows, pool.map(_metrics_job, recs)):
        row.update(m)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "per_image.csv", index=False)
    return df


def load_trained_ae(arch, seed, device):
    """学習した AE（1,000,000 更新時点の重み）を読み込む．

    Args:
        arch (str): "theis" または "3layer"．
        seed (int): seed．
        device (str): 計算デバイス．
    Returns:
        torch.nn.Module: 評価モードの AE．
    """
    path = run_dir(arch, 1e-4, 32, seed) / "final_model.pth"
    if not path.exists():
        raise FileNotFoundError(f"学習が終わっていない: {path}")
    return load_model(MODEL_CLASSES[arch], str(path), seed, latent_channels=96).to(device).eval()


def features_for(ae, tag, device):
    """学習特徴量を作り，outputs/.../features/{tag}.pt に保存する（保存済みなら読み込む）．

    Args:
        ae (torch.nn.Module): AE．
        tag (str): 保存名．
        device (str): 計算デバイス．
    Returns:
        torch.Tensor: (N_TRAIN, D)（device 上）．
    """
    path = OUTPUT_ROOT / "features" / f"{tag}.pt"
    if path.exists():
        return torch.load(path)["Z"].to(device)
    path.parent.mkdir(parents=True, exist_ok=True)
    Z = extract_features(ae)
    torch.save({"Z": Z.cpu(), "n_train": N_TRAIN, "patch_seed": 0, "images": "DIV2K train 0001-0700"}, path)
    return Z


def prelim(device):
    """Step 2：再現 CAE の Encoder / Decoder で，V の設定（c，center）を検証パッチの PSNR で決める．

    Args:
        device (str): 計算デバイス．
    Returns:
        dict: 選んだ設定と全条件の結果（prelim/choice.json にも保存）．
    """
    out = OUTPUT_ROOT / "prelim"
    out.mkdir(parents=True, exist_ok=True)
    ae = load_cae_as_ae(CAE_PRELIM_WEIGHT).to(device).eval()
    Z = features_for(ae, "prelim_cae_alpha0.01_96", device)
    patches = valid_patches()
    results = []
    for dt, (c, center) in itertools.product(PRELIM_DTS, PRELIM_SETTINGS):
        P = learn(Z, dt, c, center, 0, desc=f"prelim D̃={dt} c={c} center={center}")
        res = {"dt": dt, "c": c, "center": center, "psnr": patch_psnr(ae, P, patches),
               **{k: P[k] for k in ("train_rel_err", "used_patterns", "iterations", "stop_reason", "time_sec")}}
        results.append(res)
        print(json.dumps(res, ensure_ascii=False), flush=True)
    df = pd.DataFrame(results)
    df.to_csv(out / "results.csv", index=False)
    mean = df.groupby(["c", "center"])["psnr"].mean().sort_values(ascending=False)
    best_c, best_center = mean.index[0]
    choice = {"c": best_c, "center": bool(best_center), "mean_psnr": {f"{c}|{ce}": v for (c, ce), v in mean.items()},
              "cae_unquantized_psnr": patch_psnr(ae, None, patches), "weights": str(CAE_PRELIM_WEIGHT)}
    json.dump(choice, open(out / "choice.json", "w"), indent=2, ensure_ascii=False)
    print(json.dumps(choice, indent=2, ensure_ascii=False))
    return choice


def load_choice():
    """予備実験で決めた設定を読み込む．

    Returns:
        dict: {"c": str, "center": bool, ...}．
    """
    path = OUTPUT_ROOT / "prelim" / "choice.json"
    if not path.exists():
        raise FileNotFoundError("予備実験（prelim）が終わっていない")
    return json.load(open(path))


def check(device, archs):
    """Step 4 の最初：学習した AE（seed 0）の D̃ = 64 で，予備実験の設定が妥当かを確認する．

    Args:
        device (str): 計算デバイス．
        archs (list[str]): 確認する構造．
    Returns:
        bool: 全ての構造で，選んだ設定より CHECK_MARGIN_DB 以上よい設定がなければ True．
    """
    choice, patches, ok, rows = load_choice(), valid_patches(), True, []
    for arch in archs:
        ae = load_trained_ae(arch, 0, device)
        Z = features_for(ae, f"{arch}_seed0", device)
        res = {f"{c}|{ce}": patch_psnr(ae, learn(Z, CHECK_DT, c, ce, 0, desc=f"check {arch} {c} {ce}"), patches)
               for c, ce in PRELIM_SETTINGS}
        chosen = res[f"{choice['c']}|{choice['center']}"]
        better = {k: v for k, v in res.items() if v >= chosen + CHECK_MARGIN_DB}
        ok &= not better
        rows.append({"arch": arch, "psnr": res, "chosen": chosen, "better_by_margin": better})
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    json.dump({"choice": choice, "dt": CHECK_DT, "results": rows, "ok": ok},
              open(OUTPUT_ROOT / "prelim" / "check.json", "w"), indent=2, ensure_ascii=False)
    return ok


def run_one(ae, Z, arch, seed, dt, choice, images, pool, patches):
    """1 条件（構造，seed，D̃）の V を学習し，評価する．

    Args:
        ae (torch.nn.Module): AE．
        Z (torch.Tensor): 学習特徴量．
        arch (str): 構造．
        seed (int): seed．
        dt (int): D̃．
        choice (dict): 予備実験の設定．
        images (dict[str, list]): {"kodak": [...], "valid": [...]}．
        pool (multiprocessing.Pool): 指標計算用．
        patches (torch.Tensor): 検証パッチ．
    Returns:
        dict: 要約．
    """
    out = OUTPUT_ROOT / f"vpcae_{arch}" / f"Dt{dt}" / str(seed)
    if (out / "summary.json").exists():
        return json.load(open(out / "summary.json"))
    out.mkdir(parents=True, exist_ok=True)
    P = learn(Z, dt, choice["c"], choice["center"], seed, desc=f"{arch} s{seed} D̃={dt}")
    torch.save({"V": P["V"].cpu(), "mu": P["mu"].cpu(), "tol": P["tol"], "s": P["s"]}, out / "patterns.pt")
    json.dump(P["history"], open(out / "history.json", "w"), indent=1)
    kodak = evaluate_images(ae, P, images["kodak"], out / "kodak", True, pool)
    valid = evaluate_images(ae, P, images["valid"], out / "valid", False, pool)
    summary = {"arch": arch, "seed": seed, "dt": dt, "bpp": dt / 64, "c": choice["c"], "center": choice["center"],
               "n_train": int(Z.shape[0]), "infer_seed": INFER_SEED,
               **{k: P[k] for k in ("train_rel_err", "used_patterns", "iterations", "stop_reason", "time_sec", "s", "tol")},
               "valid_patch_psnr": patch_psnr(ae, P, patches),
               "kodak": kodak.drop(columns="image").median().to_dict() | kodak[["psnr", "ssim", "msssim", "bpp"]].mean().add_suffix("_mean").to_dict(),
               "valid": valid[["psnr", "ssim", "msssim", "bpp"]].mean().to_dict()}
    json.dump(summary, open(out / "summary.json", "w"), indent=2)
    print(f"[{arch} s{seed} D̃={dt}] Kodak PSNR {summary['kodak']['psnr_mean']:.2f} | valid PSNR "
          f"{summary['valid']['psnr']:.2f} | used {P['used_patterns']}/{dt} | {P['time_sec']:.0f}s", flush=True)
    return summary


def run(device, archs, seeds, dts):
    """Step 4：学習した AE ごとに全ての D̃ の V を学習し，評価する．

    Args:
        device (str): 計算デバイス．
        archs (list[str]): 構造．
        seeds (list[int]): seed．
        dts (list[int]): D̃．
    Returns:
        None
    """
    choice, patches = load_choice(), valid_patches()
    images = {"kodak": load_kodak(), "valid": load_valid_images()}
    with mp.get_context("fork").Pool(METRIC_PROCS) as pool:
        for arch, seed in itertools.product(archs, seeds):
            ae = load_trained_ae(arch, seed, device)
            Z = features_for(ae, f"{arch}_seed{seed}", device)
            ae_only = {"valid_patch_psnr": patch_psnr(ae, None, patches)}
            json.dump(ae_only, open(run_dir(arch, 1e-4, 32, seed) / "ae_only_eval.json", "w"), indent=2)
            for dt in dts:
                run_one(ae, Z, arch, seed, dt, choice, images, pool, patches)


def main(argv=None):
    """サブコマンドを実行する．"""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["prelim", "check", "run"])
    p.add_argument("--archs", nargs="+", default=["theis", "3layer"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--dts", nargs="+", type=int, default=DTS)
    args = p.parse_args(argv)
    set_precision(False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.command == "prelim":
        prelim(device)
    elif args.command == "check":
        ok = check(device, args.archs)
        print("設定は妥当" if ok else f"{CHECK_MARGIN_DB} dB 以上よい設定がある．run を進めずに報告すること")
        sys.exit(0 if ok else 2)
    else:
        run(device, args.archs, args.seeds, args.dts)


if __name__ == "__main__":
    main()
