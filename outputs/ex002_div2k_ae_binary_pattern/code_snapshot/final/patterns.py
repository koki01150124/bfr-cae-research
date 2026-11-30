"""order_013：ベクトルパターン V と二値フラグ A の学習（交互最適化と Binary Coordinate Descent）．

記法（実装では特徴量を行に持つ）:
    Z ∈ ℝ^{N×D}：特徴量（行 z_n は通常 AE の Encoder 出力の空間位置ごとの D 次元ベクトル）
    V ∈ ℝ^{D×K}：ベクトルパターン（列 v_i），K = D̃
    A ∈ {0,1}^{N×K}：パターンのフラグ（行 a_n）．z_n ≈ Σ_i A_{n,i} v_i = V a_n
目的関数:
    f(V, A) = ‖Z − A Vᵀ‖_F² + λ ‖A‖₁
V の更新（A 固定，正則化なしの最小二乗．最小ノルム解）:
    V = (Zᵀ A)(Aᵀ A)⁺   （= Z_col A_col⁺．ZᵀA と AᵀA をチャンクごとに float64 で集約し，K×K の擬似逆行列のみ計算する）
A の更新（V 固定，BCD）:
    残差 r = z − V a を保持し，座標 i = 0, 1, …, K−1 の順に走査する．
    a_i: 0→1 の変化量 Δ_i = ‖v_i‖² − 2 rᵀv_i + λ，a_i: 1→0 の変化量 Δ_i = ‖v_i‖² + 2 rᵀv_i − λ．
    Δ_i < −tol のとき反転し，r を更新する（tol は浮動小数点誤差による反転の往復を防ぐ小さな値）．
    全特徴量を並列に処理するが，同じ特徴量の中では座標ごとに最新の残差を用いる（特徴量間の計算は独立）．
    全座標の 1 走査で反転が無くなるか，最大走査回数に達したら終了する．各走査の最初に r を直接再計算して誤差の蓄積を防ぐ．

CLI（特徴量は features.py で作成）:
    .venv_pytorch/bin/python programs/ex002_div2k_ae_binary_pattern/patterns.py --tag main --n-train 100000
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import OUTPUT_ROOT  # noqa: E402

LAMBDA_PRIMES = [0.0, 0.001, 0.01, 0.1]
NUM_PATTERNS = 128
MAX_ITERS = 100
MAX_SWEEPS = 100
TOL_REL = 1e-6        # BCD の反転判定の許容誤差 tol = TOL_REL * s
OBJ_REL_STOP = 1e-6   # 交互最適化の早期終了：1 反復での目的関数の相対減少がこれ未満
CHUNK = 262_144


def objective(Z, V, A, lam, chunk=CHUNK):
    """目的関数と関連する量を計算する．

    Args:
        Z (torch.Tensor): 特徴量．形状 (N, D)．
        V (torch.Tensor): パターン．形状 (D, K)．
        A (torch.Tensor): フラグ（0 / 1 の浮動小数点）．形状 (N, K)．
        lam (float): λ．
        chunk (int): 一度に処理する行数．
    Returns:
        dict[str, float]: objective（f），recon_sq（‖Z − AVᵀ‖_F²），z_sq（‖Z‖_F²），rel_err（recon_sq / z_sq．z_sq = 0 なら nan），
            mse（recon_sq / (N D)），rel_err_centered（recon_sq / ‖Z − 1μᵀ‖_F²．μ は Z のチャネル平均．
            Z の平均成分が大きい場合に，変動成分に対する誤差の大きさを示す補助指標．分母が 0 なら nan），
            ones（‖A‖₁），ones_ratio（‖A‖₁ / (N K)）．
    """
    recon_sq = z_sq = ones = 0.0
    for s in range(0, Z.shape[0], chunk):
        z, a = Z[s:s + chunk], A[s:s + chunk]
        recon_sq += (z - a @ V.T).double().pow(2).sum().item()
        z_sq += z.double().pow(2).sum().item()
        ones += a.double().sum().item()
    n, d, k = Z.shape[0], Z.shape[1], V.shape[1]
    zc_sq = z_sq - n * Z.double().mean(dim=0).pow(2).sum().item()  # ‖Z − 1μᵀ‖_F²（チャネル平均 μ を除いた成分）
    return {"objective": recon_sq + lam * ones, "recon_sq": recon_sq, "z_sq": z_sq,
            "rel_err": recon_sq / z_sq if z_sq > 0 else float("nan"), "mse": recon_sq / (n * d),
            "rel_err_centered": recon_sq / zc_sq if zc_sq > 0 else float("nan"),
            "ones": ones, "ones_ratio": ones / (n * k)}


def bcd_sweep(V, a, r, vn, lam, tol=0.0):
    """座標 i = 0, …, K−1 を 1 回走査する（a と r はその場で更新する）．

    Args:
        V (torch.Tensor): パターン．形状 (D, K)．
        a (torch.Tensor): フラグ．形状 (n, K)．更新される．
        r (torch.Tensor): 残差 z − V a．形状 (n, D)．反転のたびに逐次更新される．
        vn (torch.Tensor): ‖v_i‖²．形状 (K,)．
        lam (float): λ．
        tol (float): 反転の判定 Δ_i < −tol の許容誤差．
    Returns:
        torch.Tensor: この走査での反転数（スカラーのテンソル）．
    """
    flips = torch.zeros((), device=a.device, dtype=torch.long)
    for i in range(V.shape[1]):
        v = V[:, i]
        g = r @ v
        ai = a[:, i]
        on = (ai == 0) & (vn[i] - 2 * g + lam < -tol)   # 0→1：Δ_i = ‖v_i‖² − 2rᵀv_i + λ
        off = (ai == 1) & (vn[i] + 2 * g - lam < -tol)  # 1→0：Δ_i = ‖v_i‖² + 2rᵀv_i − λ
        step = on.to(a.dtype) - off.to(a.dtype)          # +1: 0→1，−1: 1→0
        a[:, i] = ai + step
        r -= step[:, None] * v[None, :]
        flips += on.sum() + off.sum()
    return flips


def bcd_chunk(z, V, a, lam, max_sweeps=MAX_SWEEPS, tol=0.0):
    """1 つのチャンクに BCD を適用する（a はその場で更新する）．

    Args:
        z (torch.Tensor): 特徴量．形状 (n, D)．
        V (torch.Tensor): パターン．形状 (D, K)．
        a (torch.Tensor): 初期フラグ（0 / 1 の浮動小数点）．形状 (n, K)．更新される．
        lam (float): λ．
        max_sweeps (int): 最大走査回数．
        tol (float): 反転の判定 Δ_i < −tol の許容誤差．
    Returns:
        tuple[torch.Tensor, list[int]]: 更新後の a，各走査の反転数．
    """
    vn = V.pow(2).sum(dim=0)
    flips_per_sweep = []
    for _ in range(max_sweeps):
        r = z - a @ V.T  # 各走査の最初に残差を直接再計算し，逐次更新の丸め誤差の蓄積を防ぐ
        flips_per_sweep.append(int(bcd_sweep(V, a, r, vn, lam, tol).item()))
        if flips_per_sweep[-1] == 0:
            break
    return a, flips_per_sweep


def bcd(Z, V, A, lam, max_sweeps=MAX_SWEEPS, tol=0.0, chunk=CHUNK):
    """全特徴量に BCD を適用する（特徴量間は独立なのでチャンクに分けて処理する）．

    Args:
        Z (torch.Tensor): 特徴量．形状 (N, D)．
        V (torch.Tensor): パターン．形状 (D, K)．
        A (torch.Tensor): 初期フラグ．形状 (N, K)．更新される．
        lam (float): λ．
        max_sweeps (int): 最大走査回数．
        tol (float): 反転の判定の許容誤差．
        chunk (int): 一度に処理する行数．
    Returns:
        tuple[torch.Tensor, dict]: 更新後の A，統計（sweeps：最大の走査回数，flips：総反転数，
            flips_per_sweep：走査ごとの反転数（チャンクの和），converged：全チャンクで反転が 0 になったか）．
    """
    per_sweep, converged = [], True
    for s in range(0, Z.shape[0], chunk):
        _, f = bcd_chunk(Z[s:s + chunk], V, A[s:s + chunk], lam, max_sweeps, tol)
        converged &= f[-1] == 0
        per_sweep += [0] * (len(f) - len(per_sweep))
        for j, x in enumerate(f):
            per_sweep[j] += x
    return A, {"sweeps": len(per_sweep), "flips": int(sum(per_sweep)), "flips_per_sweep": per_sweep,
               "converged": bool(converged)}


def update_V(Z, A, chunk=CHUNK):
    """A を固定して V の最小二乗解（最小ノルム解）V = (ZᵀA)(AᵀA)⁺ を求める．

    Args:
        Z (torch.Tensor): 特徴量．形状 (N, D)．
        A (torch.Tensor): フラグ．形状 (N, K)．
        chunk (int): 集約の行数．
    Returns:
        torch.Tensor: V．形状 (D, K)，Z と同じ dtype．使われないパターン（A の列が全て 0）は零ベクトルとなる．
    """
    k, d = A.shape[1], Z.shape[1]
    G = torch.zeros(k, k, dtype=torch.float64, device=Z.device)
    H = torch.zeros(d, k, dtype=torch.float64, device=Z.device)
    for s in range(0, Z.shape[0], chunk):
        a, z = A[s:s + chunk].double(), Z[s:s + chunk].double()
        G += a.T @ a
        H += z.T @ a
    return (H @ torch.linalg.pinv(G, hermitian=True)).to(Z.dtype)


def init_patterns(Z, num_patterns, seed, a_init="bernoulli", v_scale=1.0):
    """V と A の初期値を作る．

    V は学習特徴量からランダムに選んだ num_patterns 本に v_scale を掛けたもの，
    A は a_init="bernoulli" なら各要素独立に Bernoulli(0.5)，"zero" なら全て 0 とする．
    最初の更新は BCD（A の更新）から行うため，全 0 の A から V を求めて V が 0 になる退化は起きない．

    Args:
        Z (torch.Tensor): 特徴量．形状 (N, D)．
        num_patterns (int): K = D̃．
        seed (int): 乱数シード．
        a_init (str): "bernoulli" または "zero"．
        v_scale (float): V の初期値の倍率．
    Returns:
        tuple[torch.Tensor, torch.Tensor, list[int]]: V (D, K)，A (N, K)，V に選んだ特徴量の添字．
    """
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(Z.shape[0], generator=g)[:num_patterns]
    V = (Z[idx.to(Z.device)].T * v_scale).contiguous()
    if a_init == "bernoulli":
        A = torch.bernoulli(torch.full((Z.shape[0], num_patterns), 0.5), generator=g).to(Z.device, Z.dtype)
    elif a_init == "zero":
        A = torch.zeros(Z.shape[0], num_patterns, device=Z.device, dtype=Z.dtype)
    else:
        raise ValueError(f"未知の a_init: {a_init}")
    return V, A, idx.tolist()


def learn_patterns(Z, num_patterns, lam, tol, seed=0, a_init="bernoulli", v_scale=1.0, max_iters=MAX_ITERS,
                   max_sweeps=MAX_SWEEPS, obj_rel_stop=OBJ_REL_STOP, desc=""):
    """交互最適化で V と A を学習する（各反復は A の更新（BCD）→ V の更新の順）．

    Args:
        Z (torch.Tensor): 学習特徴量．形状 (N, D)．
        num_patterns (int): K = D̃．
        lam (float): λ．
        tol (float): BCD の許容誤差．
        seed (int): 初期化の乱数シード．
        a_init (str): A の初期値（init_patterns を参照）．
        v_scale (float): V の初期値の倍率．
        max_iters (int): 交互最適化の最大反復回数．
        max_sweeps (int): 1 回の BCD の最大走査回数．
        obj_rel_stop (float): 1 反復での目的関数の相対減少がこれ未満なら終了する．
        desc (str): 進捗表示の名前．
    Returns:
        tuple[torch.Tensor, torch.Tensor, dict]: V (D, K)，A (N, K)，履歴（init，iters（反復ごとの記録），stop_reason）．
    """
    V, A, idx = init_patterns(Z, num_patterns, seed, a_init, v_scale)
    init = objective(Z, V, A, lam)
    hist = {"init": {**init, "v_feature_index": idx}, "iters": [], "stop_reason": "max_iters"}
    prev = init["objective"]
    bar = tqdm(range(1, max_iters + 1), leave=False, desc=desc)
    for it in bar:
        t0 = time.time()
        A, st = bcd(Z, V, A, lam, max_sweeps, tol)
        torch.cuda.synchronize() if Z.is_cuda else None
        t_bcd = time.time() - t0
        after_a = objective(Z, V, A, lam)
        t1 = time.time()
        V = update_V(Z, A)
        t_v = time.time() - t1
        after_v = objective(Z, V, A, lam)
        used = int((A.sum(dim=0) > 0).sum().item())
        hist["iters"].append({"iter": it, "objective_after_A": after_a["objective"], "objective": after_v["objective"],
                              "rel_err": after_v["rel_err"], "rel_err_centered": after_v["rel_err_centered"],
                              "mse": after_v["mse"], "ones_ratio": after_v["ones_ratio"],
                              "flips": st["flips"], "sweeps": st["sweeps"], "bcd_converged": st["converged"],
                              "used_patterns": used, "time_bcd": t_bcd, "time_v": t_v})
        bar.set_postfix(obj=f"{after_v['objective']:.4g}", rel=f"{after_v['rel_err']:.4f}",
                        ones=f"{after_v['ones_ratio']:.3f}", flips=st["flips"])
        if st["flips"] == 0:
            hist["stop_reason"] = "no_flip"  # A が変化しないため V も変化しない（不動点）
            break
        if prev - after_v["objective"] < obj_rel_stop * abs(prev):
            hist["stop_reason"] = "objective_plateau"
            break
        prev = after_v["objective"]
    return V, A, hist


def encode(Z, V, lam, tol, a_init="zero", seed=0, max_sweeps=MAX_SWEEPS):
    """V を固定して特徴量を二値フラグに符号化する（推論）．

    Args:
        Z (torch.Tensor): 特徴量．形状 (N, D)．
        V (torch.Tensor): パターン．形状 (D, K)．
        lam (float): λ．
        tol (float): BCD の許容誤差．
        a_init (str): "zero"（全て 0 から開始）または "bernoulli"（Bernoulli(0.5)，seed で固定）．
        seed (int): a_init="bernoulli" の乱数シード．
        max_sweeps (int): 最大走査回数．
    Returns:
        tuple[torch.Tensor, dict]: A (N, K)，BCD の統計．
    """
    if a_init == "zero":
        A = torch.zeros(Z.shape[0], V.shape[1], device=Z.device, dtype=Z.dtype)
    else:
        g = torch.Generator().manual_seed(seed)
        A = torch.bernoulli(torch.full((Z.shape[0], V.shape[1]), 0.5), generator=g).to(Z.device, Z.dtype)
    return bcd(Z, V, A, lam, max_sweeps, tol)


def pattern_dir(tag, lam_prime, root=OUTPUT_ROOT):
    """パターンの学習結果の保存先を返す．

    Returns:
        Path: {root}/bp_ae/{tag}/lam{λ'}/．
    """
    return Path(root) / "bp_ae" / tag / f"lam{lam_prime:g}"


def run_condition(Z, Z_held, lam_prime, s, args, device):
    """1 つの λ' について V を学習し，学習特徴量と held-out 特徴量で評価して保存する．

    Args:
        Z (torch.Tensor): 学習特徴量．形状 (N, D)．
        Z_held (torch.Tensor): held-out 特徴量．形状 (N', D)．
        lam_prime (float): λ'（λ = λ' s）．
        s (float): 学習特徴量の二乗ノルムの平均．
        args (argparse.Namespace): CLI 引数．
        device (str): 計算デバイス．
    Returns:
        dict: 要約．
    """
    out = pattern_dir(args.tag, lam_prime, args.output_root)
    if (out / "summary.json").exists() and not args.overwrite:
        print(f"[skip] 学習済み: {out}")
        return json.load(open(out / "summary.json"))
    out.mkdir(parents=True, exist_ok=True)
    lam, tol = lam_prime * s, TOL_REL * s
    t0 = time.time()
    V, A, hist = learn_patterns(Z, args.num_patterns, lam, tol, args.init_seed, args.a_init, args.v_scale,
                                args.max_iters, args.max_sweeps, desc=f"λ'={lam_prime:g}")
    t_learn = time.time() - t0
    t1 = time.time()
    A_held, st_held = encode(Z_held, V, lam, tol, args.infer_init, args.init_seed, args.max_sweeps)
    torch.cuda.synchronize() if Z.is_cuda else None
    t_held = time.time() - t1
    final, held = objective(Z, V, A, lam), objective(Z_held, V, A_held, lam)
    usage = A.mean(dim=0).cpu().numpy()
    summary = {"tag": args.tag, "lambda_prime": lam_prime, "lambda": lam, "s": s, "tol": tol,
               "num_patterns": args.num_patterns, "n_train": Z.shape[0], "n_heldout": Z_held.shape[0],
               "init_seed": args.init_seed, "a_init": args.a_init, "v_scale": args.v_scale, "infer_init": args.infer_init,
               "max_iters": args.max_iters, "max_sweeps": args.max_sweeps, "obj_rel_stop": OBJ_REL_STOP,
               "iterations": len(hist["iters"]), "stop_reason": hist["stop_reason"], "time_learn_sec": t_learn,
               "train": final, "heldout": {**held, "bcd": st_held, "time_sec": t_held},
               "used_patterns": int((usage > 0).sum()), "pattern_usage": usage.tolist(),
               "pattern_sqnorm": V.pow(2).sum(dim=0).cpu().tolist(), "device": device}
    torch.save({"V": V.cpu(), "lambda": lam, "lambda_prime": lam_prime, "s": s, "tol": tol}, out / "patterns.pt")
    np.savez_compressed(out / "A_train.npz", bits=np.packbits(A.cpu().numpy().astype(bool), axis=1),
                        shape=np.array(A.shape))
    json.dump(hist, open(out / "history.json", "w"), indent=1)
    json.dump(summary, open(out / "summary.json", "w"), indent=2, ensure_ascii=False)
    print(f"[λ'={lam_prime:g}] iters {len(hist['iters'])}（{hist['stop_reason']}）| train rel_err {final['rel_err']:.4f} "
          f"ones {final['ones_ratio']:.3f} | held-out rel_err {held['rel_err']:.4f} ones {held['ones_ratio']:.3f} | "
          f"used {summary['used_patterns']}/{args.num_patterns} | {t_learn:.1f} s", flush=True)
    return summary


def parse_args(argv=None):
    """コマンドライン引数を解析する．"""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", required=True, help="保存先の名前（例：prelim，main）")
    p.add_argument("--features", default=str(OUTPUT_ROOT / "features" / "features.pt"))
    p.add_argument("--n-train", type=int, default=100_000, help="学習特徴量の本数（features の先頭から使用）")
    p.add_argument("--n-heldout", type=int, default=None)
    p.add_argument("--lambda-primes", nargs="+", type=float, default=LAMBDA_PRIMES)
    p.add_argument("--num-patterns", type=int, default=NUM_PATTERNS)
    p.add_argument("--init-seed", type=int, default=0)
    p.add_argument("--a-init", default="bernoulli", choices=["bernoulli", "zero"])
    p.add_argument("--v-scale", type=float, default=1.0)
    p.add_argument("--infer-init", default="zero", choices=["zero", "bernoulli"])
    p.add_argument("--max-iters", type=int, default=MAX_ITERS)
    p.add_argument("--max-sweeps", type=int, default=MAX_SWEEPS)
    p.add_argument("--output-root", default=str(OUTPUT_ROOT))
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    """特徴量を読み込み，全ての λ' について V を学習する．"""
    args = parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    feats = torch.load(args.features, weights_only=False)
    Z = feats["train"][:args.n_train].to(device)
    Z_held = feats["heldout"][:args.n_heldout].to(device)
    s = Z.double().pow(2).sum(dim=1).mean().item()  # λ の正規化に用いる s（学習特徴量のみから計算）
    print(f"[patterns] tag={args.tag} | N={Z.shape[0]} | held-out={Z_held.shape[0]} | D={Z.shape[1]} | "
          f"K={args.num_patterns} | s={s:.4f} | λ'={args.lambda_primes}", flush=True)
    for lam_prime in args.lambda_primes:
        run_condition(Z, Z_held, lam_prime, s, args, device)


if __name__ == "__main__":
    main()
