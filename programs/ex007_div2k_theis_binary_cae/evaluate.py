"""order_022：VP-CAE の V の学習と，VP-CAE・二値 CAE の Kodak24 での評価（ビット反転なし）．

VP-CAE（2 段階の手順．先輩の定式化 z ≈ V a，μ なし）:
    AE      : ex003 の Theis 構造の AE（D = 96，seed 0〜2，final_model.pth）．
    V       : ex003 の学習特徴量 features/theis_seed{s}.pt（10 万本）から，ex003 の vpcae.learn で学習する
              （c = 2/D̃，μ なし，λ = 0，交互最適化の上限 100 回，V の学習の seed は AE と同じ）．
              seed 0 の D̃ = 128 は order_021（ex006）で学習した V をそのまま用いる．
    符号化  : Encoder → BCD（ex003 の bcd_encode）→ a ∈ {0,1}^D̃（1 位置あたり）．
二値 CAE: train.py で学習した final_model.pth（1,000,000 更新時点）．学習が終わっていない条件は飛ばす．
評価（両手法で同じ）:
    Kodak24 の各画像を符号にし，ビット列のファイル（kodak/bits/{画像名}.bin）に書き出して読み戻してから復号する．
    bpp はファイルのバイト数 × 8 / (H × W)．指標は再現実装の metrics.py（PSNR，SSIM，MS-SSIM．0〜255 の RGB）．
    MS-SSIM が NaN になった画像は，ex006 と同じく 0 として平均し，msssim_nan に記録する．
    seed 0 の復元画像は kodak/recon/{画像名}.png に保存する（Git では追跡しない）．
保存先:
    outputs/ex007_div2k_theis_binary_cae/vpcae/Dt{D̃}/{seed}/       patterns.pt，kodak/per_image.csv，summary.json
    outputs/ex007_div2k_theis_binary_cae/binary_cae/C{C}_lr0.0001_bs32/{seed}/kodak/per_image.csv，kodak/summary.json
summary.json がある条件は飛ばす（--force で評価し直す）．
--interim C SEED : 学習途中の二値 CAE（checkpoint.pth の重み）を評価し，{run}/kodak_interim/ に保存する（暫定の確認用．
                   学習中のファイルは読むだけで，学習には影響しない）．

実行例:
    .venv_pytorch/bin/python programs/ex007_div2k_theis_binary_cae/evaluate.py --part vp
    .venv_pytorch/bin/python programs/ex007_div2k_theis_binary_cae/evaluate.py --part binary
    .venv_pytorch/bin/python programs/ex007_div2k_theis_binary_cae/evaluate.py --interim 128 0
"""

import argparse
import itertools
import json
import math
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
from ext import EX003_OUT, EX006_OUT, OUTPUT_ROOT, d3, m3, set_precision, tm, v3  # noqa: E402
from model import LATENT_CHANNELS, TheisBinaryCAE, load_model, pack_bits, unpack_bits  # noqa: E402
from train import SEEDS, run_dir  # noqa: E402

DTS = list(LATENT_CHANNELS)  # D̃ = C = 128，64，32，16
VP_C = "2/Dt"
METRIC_PROCS = 12
RECON_SEEDS = [0]
P_KEYS = ("V", "mu", "tol", "s", "train_rel_err", "iterations", "stop_reason", "used_patterns", "time_sec")


def vp_dir(dt, seed):
    """VP-CAE の保存先を返す．

    Args:
        dt (int): D̃．
        seed (int): seed．
    Returns:
        Path: outputs/ex007_div2k_theis_binary_cae/vpcae/Dt{dt}/{seed}/．
    """
    return OUTPUT_ROOT / "vpcae" / f"Dt{dt}" / str(seed)


def load_or_learn_v(dt, seed):
    """VP-CAE の V を読み込む（無ければ学習して patterns.pt に保存する）．

    Args:
        dt (int): D̃．
        seed (int): seed（AE と V の学習の seed）．
    Returns:
        dict: V (96, D̃)，mu（零ベクトル），tol，学習の情報（GPU 上）．
    """
    path = vp_dir(dt, seed) / "patterns.pt"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        if dt == 128 and seed == 0:  # order_021 で学習した V（同じ設定）を用いる
            P = torch.load(EX006_OUT / "vpcae" / "0" / "patterns.pt")
            P["source"] = "ex006_kodak_bsc_2bpp/vpcae/0/patterns.pt"
        else:
            Z = torch.load(EX003_OUT / "features" / f"theis_seed{seed}.pt")["Z"].cuda()
            learned = v3.learn(Z, dt, VP_C, False, seed, desc=f"learn V D̃={dt} s{seed}")
            P = {k: (learned[k].cpu() if torch.is_tensor(learned[k]) else learned[k]) for k in P_KEYS}
            P["source"] = f"ex003 features theis_seed{seed}.pt, vpcae.learn(c={VP_C}, center=False, seed={seed})"
            del Z
        torch.save(P, path)
    P = torch.load(path)
    assert float(P["mu"].abs().max()) == 0.0, "μ が零でない V は用いない（先輩の定式化）"
    return {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in P.items()}


class VPCodec:
    """VP-CAE の符号化と復号．"""

    def __init__(self, seed, dt):
        """
        Args:
            seed (int): AE と V の seed．
            dt (int): D̃．
        """
        self.ae = v3.load_trained_ae("theis", seed, "cuda")
        self.P = load_or_learn_v(dt, seed)
        self.dt = dt

    @torch.no_grad()
    def encode(self, x):
        """画像を二値の符号にする．

        Args:
            x (torch.Tensor): (1,3,H',W')，0〜255（8 の倍数にパディング済み）．
        Returns:
            torch.Tensor: (1,D̃,h,w) の 0/1．
        """
        z = self.ae.encode(x)
        A, _ = v3.bcd_encode(d3.latent_to_rows(z), self.P)
        h, w = z.shape[2:]
        return A.T.reshape(self.dt, h, w)[None].contiguous()

    @torch.no_grad()
    def decode(self, b):
        """符号から画像を復元する．

        Args:
            b (torch.Tensor): (1,D̃,h,w) の 0/1．
        Returns:
            torch.Tensor: (1,3,8h,8w)（クリップ前，0〜255 のスケール）．
        """
        return self.ae.decode(torch.einsum("dk,bkhw->bdhw", self.P["V"], b))


class BinaryCodec:
    """二値 CAE の符号化と復号．"""

    def __init__(self, weight_path, latent_channels, seed):
        """
        Args:
            weight_path (Path): final_model.pth．
            latent_channels (int): C．
            seed (int): seed．
        """
        self.model = load_model(TheisBinaryCAE, str(weight_path), seed, latent_channels=latent_channels).cuda().eval()

    @torch.no_grad()
    def encode(self, x):
        """画像を二値の符号にする．

        Args:
            x (torch.Tensor): (1,3,H',W')，0〜255．
        Returns:
            torch.Tensor: (1,C,h,w) の 0/1．
        """
        return self.model.encode(x)

    @torch.no_grad()
    def decode(self, b):
        """符号から画像を復元する．

        Args:
            b (torch.Tensor): (1,C,h,w) の 0/1．
        Returns:
            torch.Tensor: (1,3,8h,8w)（クリップ前）．
        """
        return self.model.decode(b)


def _metrics(args):
    """プール用：1 枚の指標を計算する．

    Args:
        args (tuple[np.ndarray, np.ndarray]): (原画像，復元画像)，どちらも (H,W,3) uint8．
    Returns:
        dict[str, float]: psnr，ssim，msssim．
    """
    return tm.all_metrics(*args)


def evaluate_kodak(codec, out_dir, kodak, pool, save_recon, sub="kodak"):
    """Kodak24 で符号化・ファイルの書き出し・読み戻し・復号・指標の計算を行う．

    Args:
        codec (VPCodec | BinaryCodec): 符号化器と復号器．
        out_dir (Path): 保存先（kodak/ を作る）．
        kodak (list[tuple[str, np.ndarray]]): (画像名，(H,W,3) uint8)．
        pool (multiprocessing.Pool): 指標の計算用．
        save_recon (bool): 復元画像を保存するか．
        sub (str): 保存先のサブディレクトリ名．
    Returns:
        pd.DataFrame: 画像ごとの bpp，psnr，ssim，msssim，msssim_nan．
    """
    kd = Path(out_dir) / sub
    (kd / "bits").mkdir(parents=True, exist_ok=True)
    if save_recon:
        (kd / "recon").mkdir(parents=True, exist_ok=True)
    rows, jobs = [], []
    for name, img in tqdm(kodak, leave=False, desc=str(out_dir.relative_to(OUTPUT_ROOT))):
        x, (h, w) = d3.to_tensor(img)
        b = codec.encode(x.cuda())
        shape = tuple(b.shape[1:])
        path = kd / "bits" / f"{name}.bin"
        path.write_bytes(pack_bits(b))
        b_read = unpack_bits(path.read_bytes(), shape).cuda()
        assert torch.equal(b_read, b.float()), "読み戻したビット列が一致しない"
        rec = m3.round_image(codec.decode(b_read)[..., :h, :w])
        if save_recon:
            Image.fromarray(rec).save(kd / "recon" / f"{name}.png")
        rows.append({"image": name, "bits": int(np.prod(shape)), "bytes": path.stat().st_size,
                     "bpp": path.stat().st_size * 8 / (h * w)})
        jobs.append(pool.apply_async(_metrics, ((img, rec),)))
    for row, job in zip(rows, jobs):
        m = job.get()
        row.update(psnr=m["psnr"], ssim=m["ssim"], msssim_nan=bool(math.isnan(m["msssim"])),
                   msssim=0.0 if math.isnan(m["msssim"]) else m["msssim"])
    df = pd.DataFrame(rows)
    df.to_csv(kd / "per_image.csv", index=False)
    return df


def summarize(df, info):
    """画像ごとの結果を平均して summary.json の内容にする．

    Args:
        df (pd.DataFrame): evaluate_kodak の戻り値．
        info (dict): 手法・条件の情報．
    Returns:
        dict: info に bpp，psnr，ssim，msssim の平均と msssim_nan の数を加えたもの．
    """
    return {**info, **{k: float(df[k].mean()) for k in ("bpp", "psnr", "ssim", "msssim")},
            "msssim_nan": int(df["msssim_nan"].sum()), "n_images": len(df)}


def run_vp(seeds, dts, kodak, pool, force):
    """VP-CAE の全条件（D̃ × seed）を評価する．

    Args:
        seeds (list[int]): seed．
        dts (list[int]): D̃．
        kodak (list): Kodak24．
        pool (multiprocessing.Pool): 指標の計算用．
        force (bool): 評価済みでも評価し直すか．
    Returns:
        None
    """
    for seed, dt in itertools.product(seeds, dts):
        out = vp_dir(dt, seed)
        if (out / "summary.json").exists() and not force:
            print(f"[skip] {out}")
            continue
        t0 = time.time()
        codec = VPCodec(seed, dt)
        df = evaluate_kodak(codec, out, kodak, pool, seed in RECON_SEEDS)
        info = {"method": "vpcae", "dt": dt, "seed": seed, "train_rel_err": codec.P.get("train_rel_err"),
                "v_iterations": codec.P.get("iterations"), "v_source": codec.P.get("source"),
                "eval_sec": time.time() - t0}
        json.dump(summarize(df, info), open(out / "summary.json", "w"), indent=2, ensure_ascii=False)
        print(f"[vp] D̃={dt} seed {seed}: PSNR {df['psnr'].mean():.2f} dB, bpp {df['bpp'].mean():.4f}", flush=True)
        del codec
        torch.cuda.empty_cache()


def run_binary(seeds, channels, kodak, pool, force):
    """二値 CAE の学習済みの全条件（C × seed）を評価する．

    Args:
        seeds (list[int]): seed．
        channels (list[int]): C．
        kodak (list): Kodak24．
        pool (multiprocessing.Pool): 指標の計算用．
        force (bool): 評価済みでも評価し直すか．
    Returns:
        None
    """
    for seed, c in itertools.product(seeds, channels):
        rd = run_dir(c, 1e-4, 32, seed)
        if not (rd / "finished.json").exists():
            print(f"[skip] 学習が終わっていない: {rd}")
            continue
        if (rd / "kodak" / "summary.json").exists() and not force:
            print(f"[skip] {rd}")
            continue
        t0 = time.time()
        codec = BinaryCodec(rd / "final_model.pth", c, seed)
        df = evaluate_kodak(codec, rd, kodak, pool, seed in RECON_SEEDS)
        info = {"method": "binary_cae", "latent_channels": c, "seed": seed, "weights": "final_model.pth",
                "eval_sec": time.time() - t0}
        json.dump(summarize(df, info), open(rd / "kodak" / "summary.json", "w"), indent=2, ensure_ascii=False)
        print(f"[binary] C={c} seed {seed}: PSNR {df['psnr'].mean():.2f} dB, bpp {df['bpp'].mean():.4f}", flush=True)
        del codec
        torch.cuda.empty_cache()


def run_interim(c, seed, kodak, pool):
    """学習途中の二値 CAE（checkpoint.pth）を評価する（暫定の確認用）．

    Args:
        c (int): C．
        seed (int): seed．
        kodak (list): Kodak24．
        pool (multiprocessing.Pool): 指標の計算用．
    Returns:
        None
    """
    rd = run_dir(c, 1e-4, 32, seed)
    ckpt = torch.load(rd / "checkpoint.pth", map_location="cpu", weights_only=False)
    codec = BinaryCodec.__new__(BinaryCodec)
    codec.model = TheisBinaryCAE(c)
    codec.model.load_state_dict(ckpt["model"])
    codec.model = codec.model.cuda().eval()
    t0 = time.time()
    df = evaluate_kodak(codec, rd, kodak, pool, seed in RECON_SEEDS, sub="kodak_interim")
    info = {"method": "binary_cae", "latent_channels": c, "seed": seed, "weights": "checkpoint.pth (interim)",
            "epoch": ckpt["state"]["epoch"], "step": ckpt["state"]["step"], "eval_sec": time.time() - t0}
    json.dump(summarize(df, info), open(rd / "kodak_interim" / "summary.json", "w"), indent=2, ensure_ascii=False)
    print(f"[interim] C={c} seed {seed} step {info['step']}: PSNR {df['psnr'].mean():.2f} dB", flush=True)


def main(argv=None):
    """VP-CAE と二値 CAE を評価する．"""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--part", choices=["vp", "binary", "all"], default="all")
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--dts", nargs="+", type=int, default=DTS, help="D̃（VP-CAE）と C（二値 CAE）")
    p.add_argument("--force", action="store_true")
    p.add_argument("--interim", nargs=2, type=int, metavar=("C", "SEED"), help="学習途中の重みを評価する")
    args = p.parse_args(argv)
    with mp.get_context("fork").Pool(METRIC_PROCS) as pool:  # CUDA を使う前に fork する
        set_precision(False)
        kodak = d3.load_kodak()
        if args.interim:
            run_interim(*args.interim, kodak, pool)
            return
        if args.part in ("vp", "all"):
            run_vp(args.seeds, args.dts, kodak, pool, args.force)
        if args.part in ("binary", "all"):
            run_binary(args.seeds, args.dts, kodak, pool, args.force)


if __name__ == "__main__":
    main()
