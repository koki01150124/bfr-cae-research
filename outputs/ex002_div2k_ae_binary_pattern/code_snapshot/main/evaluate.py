"""order_013：DIV2K Validation 100 枚での評価（通常 AE，二値 CAE，BP-AE（λ' 別），参考：ex001 の 2 bpp CAE）．

手順（全条件で共通）:
    画像全体を読み込み，右端・下端を 8 の倍数まで反射パディングして符号化・復号し，元の大きさに切り戻して評価する．
    指標は切り戻した float の復元画像（値域 [0,1]）と原画像で画像ごとに計算し，100 枚で平均する．
        MSE / PSNR（ex001 と同一：画像ごとの MSE から PSNR を求めて平均．MSE の下限 1e-10）
        SSIM / MS-SSIM（pytorch_msssim，data_range=1，win_size=7．ex001 と同一）
    潜在符号の bpp = 送信ビット数 / (元の H × W)．ビット数 = 符号次元 × (H'/8) × (W'/8)（H', W' はパディング後）．
        V，モデル重み，ヘッダの転送費用は含まない．通常 AE は未定義（None）．
    BP-AE: 位置ごとの z に V を固定した BCD（初期値・λ・tol・最大走査回数は V の学習時の summary.json と同一）で a を求め，
        d(Va) で復元する．
    時間: GPU を同期して計測する．各条件の最初に同じ大きさのダミー画像で 1 回ウォームアップする．
        符号化 = パディング後の画像の Encoder（BP-AE は + BCD），復号 = （BP-AE は Va の計算 +）Decoder．
出力: outputs/ex002_div2k_ae_binary_pattern/eval/{condition}.json（画像ごとの値と平均），recon/{condition}/{画像名}.png

実行例:
    .venv_pytorch/bin/python programs/ex002_div2k_ae_binary_pattern/evaluate.py --tag main
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pytorch_msssim import ms_ssim, ssim
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import crop_to, latent_to_rows, list_valid, load_image, pad_to_multiple, rows_to_latent  # noqa: E402
from model import SimpleAE, import_ex001, load_model  # noqa: E402
from patterns import LAMBDA_PRIMES, MAX_SWEEPS, encode, pattern_dir  # noqa: E402
from train import OUTPUT_ROOT, per_image_mse, psnr_from_mse, run_dir  # noqa: E402

EX001_CAE_RUN = OUTPUT_ROOT.parents[0] / "ex0011_div2k_bfr_cae_div2kval" / "cae" / "lc128_lr0.0001_ber0.1_bs32"
EX001_SEEDS = [0, 1, 2]


def sync(device):
    """GPU の処理の完了を待つ（時間計測用）．"""
    if device == "cuda":
        torch.cuda.synchronize()


def image_quality(x, x_hat):
    """1 枚の画像の画質指標を計算する．

    Args:
        x (torch.Tensor): 原画像．形状 (1,3,H,W)，値域 [0,1]．
        x_hat (torch.Tensor): 復元画像．形状 (1,3,H,W)．
    Returns:
        dict[str, float]: mse，psnr，ssim，ms_ssim．
    """
    mse = per_image_mse(x_hat, x)
    return {"mse": mse.item(), "psnr": psnr_from_mse(mse).item(),
            "ssim": ssim(x_hat, x, data_range=1.0, size_average=True, win_size=7).item(),
            "ms_ssim": ms_ssim(x_hat, x, data_range=1.0, size_average=True, win_size=7).item()}


class Codec:
    """条件ごとの符号化・復号（encode は送信する符号，decode は復元画像を返す）．"""

    def __init__(self, kind, model, device, V=None, lam=0.0, tol=0.0, max_sweeps=MAX_SWEEPS, infer_init="zero", seed=0):
        """
        Args:
            kind (str): "ae"，"cae"，"bp"，"ex001_cae"．
            model (nn.Module): 学習済みモデル（評価モード）．
            device (str): 計算デバイス．
            V (torch.Tensor | None): BP-AE のパターン (D, K)．
            lam (float): BP-AE の λ．
            tol (float): BP-AE の BCD の許容誤差．
            max_sweeps (int): BP-AE の BCD の最大走査回数．
            infer_init (str): BP-AE の BCD の初期値（"zero" または "bernoulli"）．
            seed (int): infer_init="bernoulli" の乱数シード（画像ごとに同じ seed で初期化する）．
        """
        self.kind, self.model, self.device = kind, model, device
        self.V = None if V is None else V.to(device)
        self.lam, self.tol, self.max_sweeps = lam, tol, max_sweeps
        self.infer_init, self.seed = infer_init, seed

    @torch.no_grad()
    def encode(self, xp):
        """パディング後の画像を符号化する．

        Args:
            xp (torch.Tensor): 形状 (1,3,H',W')．
        Returns:
            tuple[torch.Tensor, dict]: 符号（AE は実数潜在 (1,D,h,w)，CAE は二値潜在 (1,D,h,w)，
                BP-AE は二値フラグ (h*w, K)），付随情報（BP-AE は z，潜在の形状，BCD の統計と時間）．
        """
        if self.kind == "ex001_cae":
            return self.model.encode(xp)[1], {}
        z = self.model.encode(xp)
        if self.kind != "bp":
            return z, {}
        rows = latent_to_rows(z)
        sync(self.device)
        t0 = time.perf_counter()
        A, st = encode(rows, self.V, self.lam, self.tol, self.infer_init, self.seed, self.max_sweeps)
        sync(self.device)
        return A, {"rows": rows, "shape": z.shape, "bcd": st, "time_bcd": time.perf_counter() - t0}

    @torch.no_grad()
    def decode(self, code, info):
        """符号から画像を復元する（パディング後の大きさ）．

        Args:
            code (torch.Tensor): encode の符号．
            info (dict): encode の付随情報．
        Returns:
            torch.Tensor: 形状 (1,3,H',W')．
        """
        if self.kind == "ex001_cae":
            return self.model.decode(code)
        if self.kind == "bp":
            code = rows_to_latent(code @ self.V.T, info["shape"])
        return self.model.decode(code)

    def bits_per_position(self):
        """空間位置あたりの送信ビット数（AE は None）を返す．"""
        if self.kind == "ae":
            return None
        return self.V.shape[1] if self.kind == "bp" else 128


def save_png(x, path):
    """[0,1] の画像を 8 ビットの PNG で保存する．

    Args:
        x (torch.Tensor): 形状 (1,3,H,W)．
        path (Path): 保存先．
    """
    arr = (x[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
    Image.fromarray(arr).save(path)


def evaluate_image(codec, x, device):
    """1 枚の画像を符号化・復号して評価する．

    Args:
        codec (Codec): 条件の符号化器．
        x (torch.Tensor): 原画像．形状 (1,3,H,W)．
        device (str): 計算デバイス．
    Returns:
        tuple[dict, torch.Tensor, torch.Tensor | None]: 指標，復元画像 (1,3,H,W)，BP-AE の a（他は None）．
    """
    sync(device)
    t0 = time.perf_counter()
    xp, size = pad_to_multiple(x)
    code, info = codec.encode(xp)
    sync(device)
    t1 = time.perf_counter()
    x_hat = crop_to(codec.decode(code, info), size)
    sync(device)
    t2 = time.perf_counter()
    h, w = xp.shape[-2] // 8, xp.shape[-1] // 8
    bpp_pos = codec.bits_per_position()
    rec = {"height": size[0], "width": size[1], "padded_height": xp.shape[-2], "padded_width": xp.shape[-1],
           **image_quality(x, x_hat), "time_encode": t1 - t0, "time_decode": t2 - t1,
           "bits": None if bpp_pos is None else bpp_pos * h * w,
           "bpp": None if bpp_pos is None else bpp_pos * h * w / (size[0] * size[1])}
    if codec.kind in ("cae", "ex001_cae", "bp"):
        rec["ones_ratio"] = code.float().mean().item()
        rec["sparsity"] = 1.0 - rec["ones_ratio"]
    if codec.kind == "bp":
        rows, approx = info["rows"], code @ codec.V.T
        recon_sq, z_sq = (rows - approx).double().pow(2).sum().item(), rows.double().pow(2).sum().item()
        zc_sq = (rows.double() - rows.double().mean(dim=0)).pow(2).sum().item()  # 画像内のチャネル平均を除いた成分
        rec.update({"time_bcd": info["time_bcd"], "bcd_sweeps": info["bcd"]["sweeps"],
                    "bcd_converged": info["bcd"]["converged"], "latent_recon_sq": recon_sq, "latent_z_sq": z_sq,
                    "latent_mse": recon_sq / rows.numel(),
                    "latent_rel_err": recon_sq / z_sq if z_sq > 0 else float("nan"),
                    "latent_rel_err_centered": recon_sq / zc_sq if zc_sq > 0 else float("nan"),
                    "patterns_per_position": code.float().sum(dim=1).mean().item()})
        return rec, x_hat, code
    return rec, x_hat, None


def summarize(records):
    """画像ごとの値を平均する（latent_rel_err_total は Σ‖z − Va‖² / Σ‖z‖² の比）．

    Args:
        records (list[dict]): 画像ごとの値．
    Returns:
        dict[str, float]: 平均値．
    """
    keys = [k for k, v in records[0].items() if isinstance(v, (int, float)) and not isinstance(v, bool)]
    mean = {k: float(np.mean([r[k] for r in records])) for k in keys}
    if "latent_recon_sq" in records[0]:
        z_sq = sum(r["latent_z_sq"] for r in records)
        mean["latent_rel_err_total"] = sum(r["latent_recon_sq"] for r in records) / z_sq if z_sq > 0 else float("nan")
        mean["bcd_converged_ratio"] = float(np.mean([r["bcd_converged"] for r in records]))
    return mean


def build_codecs(args, device):
    """評価する条件の一覧を作る．

    Returns:
        list[tuple[str, Codec, dict]]: 条件名，符号化器，メタ情報．
    """
    codecs = []
    ae_w = args.ae_weights or run_dir("ae", 1e-4, 32, 0) / "checkpoint_epoch100.pth"
    cae_w = args.cae_weights or run_dir("cae", 1e-4, 32, 0) / "checkpoint_epoch100.pth"
    ae = load_model(SimpleAE, str(ae_w), mode="real").to(device).eval()
    if "ae" in args.conditions:
        codecs.append(("ae", Codec("ae", ae, device), {"weights": str(ae_w)}))
    if "cae" in args.conditions:
        cae = load_model(SimpleAE, str(cae_w), mode="binary").to(device).eval()
        codecs.append(("cae", Codec("cae", cae, device), {"weights": str(cae_w)}))
    if "bp" in args.conditions:
        targets = [(args.tag, lp) for lp in args.lambda_primes]
        targets += [(t.split(":")[0], float(t.split(":")[1])) for t in args.extra]
        for tag, lp in targets:
            pdir = pattern_dir(tag, lp, args.output_root)
            P = torch.load(pdir / "patterns.pt", weights_only=False)
            summ = json.load(open(pdir / "summary.json"))
            codecs.append((f"bp_{tag}_lam{lp:g}",
                           Codec("bp", ae, device, P["V"], P["lambda"], P["tol"], summ["max_sweeps"], summ["infer_init"],
                                 summ["init_seed"]),
                           {"weights": str(ae_w), "patterns": str(pdir), "lambda_prime": lp, "lambda": P["lambda"],
                            "s": P["s"], "tol": P["tol"], "infer_init": summ["infer_init"], "v_scale": summ["v_scale"],
                            "a_init": summ["a_init"], "init_seed": summ["init_seed"]}))
    if "ex001_cae" in args.conditions:
        ex1 = import_ex001("model")
        for seed in EX001_SEEDS:
            w = EX001_CAE_RUN / str(seed) / "checkpoint_epoch100.pth"
            if w.exists():
                m = ex1.load_model(ex1.CAE, str(w), latent_channels=128).to(device).eval()
                codecs.append((f"ex001_cae_s{seed}", Codec("ex001_cae", m, device), {"weights": str(w)}))
    return codecs


def run_condition(name, codec, meta, files, args, device):
    """1 つの条件で全画像を評価して保存する．"""
    out = Path(args.output_root) / "eval" / f"{name}.json"
    if out.exists() and not args.overwrite:
        print(f"[skip] 評価済み: {out}")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    png_dir = Path(args.output_root) / "recon" / name
    save = args.save_png and not name.startswith("ex001")
    if save:
        png_dir.mkdir(parents=True, exist_ok=True)
    x0 = pad_to_multiple(load_image(files[0])[None].to(device))[0]
    codec.decode(*codec.encode(x0))  # ウォームアップ
    records, usage = [], None
    for path in tqdm(files, leave=False, desc=name):
        x = load_image(path)[None].to(device)
        rec, x_hat, code = evaluate_image(codec, x, device)
        records.append({"image": path.name, **rec})
        if code is not None:
            usage = code.double().sum(dim=0) if usage is None else usage + code.double().sum(dim=0)
        if save:
            save_png(x_hat, png_dir / path.name)
    mean = summarize(records)
    result = {"condition": name, **meta, "num_images": len(records), "mean": mean, "images": records,
              "png_dir": str(png_dir) if save else None, "metric_note": "float の復元画像で計算（PNG は 8 ビットに量子化）",
              "bit_cost_note": "V，モデル重み，ヘッダの転送費用を含まない固定長符号のビット数"}
    if usage is not None:
        total = sum(r["padded_height"] * r["padded_width"] // 64 for r in records)
        result["pattern_usage_valid"] = (usage / total).cpu().tolist()
    json.dump(result, open(out, "w"), indent=1, ensure_ascii=False)
    print(f"[{name}] PSNR {mean['psnr']:.3f} | SSIM {mean['ssim']:.4f} | MS-SSIM {mean['ms_ssim']:.4f} | "
          f"bpp {mean.get('bpp')} | ones {mean.get('ones_ratio')} | enc {mean['time_encode']:.3f} s "
          f"dec {mean['time_decode']:.3f} s", flush=True)


def parse_args(argv=None):
    """コマンドライン引数を解析する．"""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--conditions", nargs="+", default=["ae", "cae", "bp", "ex001_cae"])
    p.add_argument("--tag", default="main")
    p.add_argument("--lambda-primes", nargs="+", type=float, default=LAMBDA_PRIMES)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--extra", nargs="*", default=[], help="追加で評価する BP-AE（tag:λ'，例 main_v0.0156:0）")
    p.add_argument("--no-png", dest="save_png", action="store_false")
    p.add_argument("--output-root", default=str(OUTPUT_ROOT))
    p.add_argument("--ae-weights", default=None, help="既定は ae の checkpoint_epoch100.pth")
    p.add_argument("--cae-weights", default=None, help="既定は cae の checkpoint_epoch100.pth")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    """全条件を評価する（時間計測のため条件は逐次に実行する）．"""
    args = parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    files = list_valid(args.limit)
    for name, codec, meta in build_codecs(args, device):
        run_condition(name, codec, meta, files, args, device)


if __name__ == "__main__":
    main()
