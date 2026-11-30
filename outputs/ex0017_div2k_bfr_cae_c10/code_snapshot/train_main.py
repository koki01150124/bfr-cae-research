"""CAE / BFR-CAE の学習 CLI．

比較手法（METHODS）:
    cae             : L = MSE(x, x_hat)
    bfr_cae_fixed   : L = (MSE(x, x_hat) + MSE(x, x_tilde)) / 2，学習 BER は常に train_ber_max
                      （参照実装 Notebook の "bitflip_fixed"，図中ラベル "BFR-CAE" に対応）
    bfr_cae_uniform : 同上，学習 BER をバッチごとに U[0, train_ber_max] から抽出
                      （参照実装 README の記述，Notebook の "bitflip_random" に対応）
    order_005 の 2x2 比較（学習 BER は train_ber_max に固定．学習時の反転マスクは専用の乱数生成器から生成）:
    bfr_cae_fixed_xor      : 2 項損失，BSC の逆伝播は代数的 XOR（条件 B）
    bfr_cae_fixed_flip     : 1 項損失 L = MSE(x, x_tilde)，BSC の逆伝播は Abs（条件 C）
    bfr_cae_fixed_flip_xor : 1 項損失，代数的 XOR（条件 D）
    （条件 A は bfr_cae_fixed：2 項損失，Abs，学習時の反転マスクは大域乱数）
    order_011 の C9 と C13 の対照（いずれも B0 = bfr_cae_fixed_xor と同じ二値化・STE・XOR・2 bpp・構造）:
    bfr_cae_c9  : L = L_B0 + λ_distill * mean((φ(z⊕m) - sg[φ(z)])^2)．φ は Decoder の中間特徴（distill_layer）
    bfr_cae_c13 : L = w * MSE(x, x_hat) + (1 - w) * MSE(x, x_tilde)（w = clean_weight ≠ 0.5．B0 は w = 0.5）
    order_011 の実行（--preset order011_screening / order011_main）では，全手法で distill_layer = 5 の特徴距離を
    記録し，ReduceLROnPlateau と best の選択は共通の検証 L_B0（scheduler_monitor = "loss_b0"）で行う．
    order_012 の C10（BER を条件とする Decoder，oracle：BSC の設定 BER p を Decoder に与える）と対照:
    bfr_cae_multi_xor : A．B0 と同じ CAE・損失を，ミニバッチごとに p ∈ train_ber_values から一様抽出して学習
    bfr_cae_c10       : B．CAEBerCond（cond_mode="ber"），x_hat = D(z, 0)，x_tilde = D(z⊕m, p)
    bfr_cae_c10_const : C．CAEBerCond（cond_mode="const"），FiLM の入力を定数に固定（構造・パラメータ数の対照）
    order_012 の実行（--preset order012_*）では，検証を val_bers の各 BER で行い，ReduceLROnPlateau と best の選択は
    その B0 形式の検証損失の単純平均（val の "loss"）で行う．

学習条件の既定値は参照実装 Notebook（01_train.ipynb）と同一:
    Adam(lr=1e-4)，ReduceLROnPlateau(min, factor=0.3, patience=3, 監視=検証損失)，
    勾配クリップ max_norm=1.0，バッチ 32，パッチ 128，50 エポック，検証 BER = train_ber_max．

データの役割（PROTOCOL = "div2k_official_val"，order_002 以降）:
    学習 = DIV2K 公式 Train HR（800 枚），検証（検証損失，ReduceLROnPlateau，best の選択）= DIV2K 公式 Validation HR（100 枚）．
    Kodak は学習経路では一切読み込まず，学習後に evaluate.py からのみ用いる．
    旧プロトコル（検証 = Kodak）の結果は outputs/ex001_div2k_bfr_cae/ に残し，新プロトコルは outputs/ex0011_div2k_bfr_cae_div2kval/ に保存する．

実行例:
    python programs/ex001_div2k_bfr_cae/train.py --methods cae bfr_cae_fixed --epochs 50
    python programs/ex001_div2k_bfr_cae/train.py --config my_config.json
"""

import argparse
import itertools
import json
import multiprocessing as mp
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".ai", "ai-dev-kit", "src"))
from data import PROJECT_ROOT, load_dataloader  # noqa: E402
from machine_learning_utils import ResultLogger  # noqa: E402
from model import CAE, decode_with_ber, flip_bits, load_model, model_spec, sample_flip_mask  # noqa: E402

EXPERIMENT = "ex0011_div2k_bfr_cae_div2kval"
PROTOCOL = "div2k_official_val"

METHODS = {
    "cae": {"objective": "clean", "ber_sampling": "fixed"},
    "bfr_cae_fixed": {"objective": "average", "ber_sampling": "fixed"},
    "bfr_cae_uniform": {"objective": "average", "ber_sampling": "uniform"},
    "bfr_cae_fixed_xor": {"objective": "average", "ber_sampling": "fixed", "bsc_grad": "xor",
                          "train_mask_rng": "dedicated"},
    "bfr_cae_fixed_flip": {"objective": "flip", "ber_sampling": "fixed", "bsc_grad": "abs",
                           "train_mask_rng": "dedicated"},
    "bfr_cae_fixed_flip_xor": {"objective": "flip", "ber_sampling": "fixed", "bsc_grad": "xor",
                               "train_mask_rng": "dedicated"},
    # order_011（λ_distill と clean_weight は METHOD_PARAMS で指定する）
    "bfr_cae_c9": {"objective": "average", "ber_sampling": "fixed", "bsc_grad": "xor",
                   "train_mask_rng": "dedicated"},
    "bfr_cae_c13": {"objective": "weighted", "ber_sampling": "fixed", "bsc_grad": "xor",
                    "train_mask_rng": "dedicated"},
    # order_012（学習 BER は train_ber_values からミニバッチごとに一様抽出．train_ber_max はその最大値）
    "bfr_cae_multi_xor": {"objective": "average", "ber_sampling": "discrete", "bsc_grad": "xor",
                          "train_mask_rng": "dedicated", "model": "cae"},
    "bfr_cae_c10": {"objective": "average", "ber_sampling": "discrete", "bsc_grad": "xor",
                    "train_mask_rng": "dedicated", "model": "ber_cond", "cond_mode": "ber"},
    "bfr_cae_c10_const": {"objective": "average", "ber_sampling": "discrete", "bsc_grad": "xor",
                          "train_mask_rng": "dedicated", "model": "ber_cond", "cond_mode": "const"},
}
# 手法ごとのハイパーパラメータ（キー名，ディレクトリ名の接頭辞）
METHOD_PARAMS = {"bfr_cae_c9": ("distill_lambda", "lam"), "bfr_cae_c13": ("clean_weight", "w")}
DISTILL_LAYER = 5  # order_011: Decoder の 3 個目の残差ブロックの出力（128 ch，H/4 x W/4）
TRAIN_MASK_SEED_OFFSET = 7_919  # 学習用反転マスク生成器のシード = seed * 1_000_003 + TRAIN_MASK_SEED_OFFSET

# ===== 探索空間と seed（CLI / --config で上書き可能）=====
# order_001: 既定値は参照実装の ex007（bpp=2，train_ber_max=0.1）相当．
SEARCH_SPACE = {
    "methods": ["cae", "bfr_cae_fixed"],
    "latent_channels": [128],
    "lr": [1e-4],
    "train_ber_max": [0.1],
    "seeds": [0],
}
DEFAULTS = {
    "epochs": 50,
    "batch_size": 32,
    "grad_clip": 1.0,
    "scheduler_factor": 0.3,
    "scheduler_patience": 3,
    "val_mask_seed": 1234,
    "data": {
        "data_source": "div2k",
        "div2k_train_dir": None,    # None なら datasets/raw/DIV2K_train_HR
        "div2k_valid_dir": None,    # None なら datasets/raw/DIV2K_valid_HR
        "patch_size": 128,
        "train_limit": None,
        "val_limit": None,
        "val_crop": None,           # None なら検証画像を 8 の倍数となる最大サイズで中央切り出し
        "num_workers": 8,
    },
}

# ===== order_011 の実験条件（--preset で選択．SEARCH_SPACE / DEFAULTS を上書きする）=====
# λ_distill: 既存 B0（100 エポック）での測定で，λ=1 の蒸留項は L_B0 の 1.1 倍（BER 0.05）〜2.3 倍（BER 0.1），
#            勾配ノルムは 0.6 倍〜3.0 倍であった．λ = 0.3 で損失比 0.7 以下・勾配比 0.9 以下となる範囲の 3 値とする．
# clean_weight: C13 の対照．B0（0.5）の両側の 2 値とする．
_ORDER011_COMMON = {"distill_layer": DISTILL_LAYER, "distill_lambda": 0.0, "clean_weight": 0.5,
                    "scheduler_monitor": "loss_b0"}
TRAIN_BER_VALUES_012 = [round(0.01 * i, 2) for i in range(11)]  # 0, 0.01, ..., 0.10
_ORDER012_COMMON = {"train_ber_values": TRAIN_BER_VALUES_012, "val_bers": [0.0, 0.05, 0.1]}
PRESETS = {
    "order011_screening": {
        "search_space": {"methods": ["bfr_cae_fixed_xor", "bfr_cae_c9", "bfr_cae_c13"], "latent_channels": [128],
                         "lr": [1e-4], "train_ber_max": [0.05, 0.1], "seeds": [0],
                         "method_values": {"bfr_cae_c9": [0.03, 0.1, 0.3], "bfr_cae_c13": [0.3, 0.7]}},
        "common": {**_ORDER011_COMMON, "epochs": 100},
        "output_root": "ex0016_div2k_bfr_cae_c9",
    },
    # スクリーニングの追加：λ = 0.03 / 0.1 / 0.3 の C9 は全て発散した（勾配を止めた教師が同じ Decoder で動く目標となるため）．
    # B0 の 100 エポックからの診断で 2500 ステップ発散しなかった λ = 0.003 を，同じ定義のまま追加する．
    "order011_screening_lam0.003": {
        "search_space": {"methods": ["bfr_cae_c9"], "latent_channels": [128], "lr": [1e-4],
                         "train_ber_max": [0.05, 0.1], "seeds": [0], "method_values": {"bfr_cae_c9": [0.003]}},
        "common": {**_ORDER011_COMMON, "epochs": 100},
        "output_root": "ex0016_div2k_bfr_cae_c9",
    },
    # 本実験：スクリーニング（100 エポック，seed 0）で発散しなかった C9（λ = 0.003）と，B0 との差が小さかった
    # C13（w = 0.7）を B0 と同条件で 200 エポック，seed 0〜2 学習する．seed 0 はスクリーニングの run から再開する．
    "order011_main": {
        "search_space": {"methods": ["bfr_cae_fixed_xor", "bfr_cae_c9", "bfr_cae_c13"], "latent_channels": [128],
                         "lr": [1e-4], "train_ber_max": [0.05, 0.1], "seeds": [0, 1, 2],
                         "method_values": {"bfr_cae_c9": [0.003], "bfr_cae_c13": [0.7]}},
        "common": {**_ORDER011_COMMON, "epochs": 200},
        "output_root": "ex0016_div2k_bfr_cae_c9",
    },
    # order_012：C10（oracle）．A / B / C は同じ学習 BER 分布・マスク・最適化・検証で比較する．
    # 学習 BER: ミニバッチごとに {0, 0.01, ..., 0.10} から一様抽出（np.random.default_rng(seed)）．
    # 検証: BER {0, 0.05, 0.10}（val_mask_seed 1234，BER ごとに生成器を初期化）の B0 形式の損失の単純平均．
    "order012_screening": {
        "search_space": {"methods": ["bfr_cae_multi_xor", "bfr_cae_c10", "bfr_cae_c10_const"], "latent_channels": [128],
                         "lr": [1e-4], "train_ber_max": [0.1], "seeds": [0]},
        "common": {**_ORDER012_COMMON, "epochs": 100},
        "output_root": "ex0017_div2k_bfr_cae_c10",
    },
    "order012_main": {
        "search_space": {"methods": ["bfr_cae_multi_xor", "bfr_cae_c10", "bfr_cae_c10_const"], "latent_channels": [128],
                         "lr": [1e-4], "train_ber_max": [0.1], "seeds": [0, 1, 2]},
        "common": {**_ORDER012_COMMON, "epochs": 200},
        "output_root": "ex0017_div2k_bfr_cae_c10",
    },
}

LOG_KEYS = ["loss", "mse_clean", "mse_flip", "psnr_clean", "psnr_flip", "mse_hat_tilde", "ber"]
GRAD_KEYS = ["grad_norm_encoder", "grad_norm_decoder"]
DISTILL_KEYS = ["loss_b0", "mse_distill"]  # order_011: distill_layer 指定時のみ記録（L_B0 と特徴距離）
FP_KEYS = ["fp_data", "fp_mask_ones"]  # 手法間の対応確認用（エポック内の入力画素値の総和，反転ビット数の総和）


def psnr_from_mse(mse):
    """画素値域 [0,1] における PSNR を計算する（参照実装と同じく mse は 1e-10 で下限処理）．

    Args:
        mse (torch.Tensor): 画像ごとの MSE．形状 (B,)．
    Returns:
        torch.Tensor: PSNR [dB]．形状 (B,)．
    """
    return 10.0 * torch.log10(1.0 / mse.clamp_min(1e-10))


def per_image_mse(a, b):
    """画像ごとの MSE を計算する．

    Args:
        a (torch.Tensor): 形状 (B, 3, H, W)．
        b (torch.Tensor): 形状 (B, 3, H, W)．
    Returns:
        torch.Tensor: 形状 (B,)．
    """
    return (a - b).pow(2).mean(dim=(1, 2, 3))


def loss_func(outputs, teacher_signals, objective, clean_weight=0.5, distill_lambda=0.0):
    """目的関数を計算する．

    Args:
        outputs (dict[str, torch.Tensor]): "x_hat"（クリーン復元，(B,3,H,W)）と "x_tilde"（反転後復元，(B,3,H,W) または None）．
            自己蒸留を行う場合は "feat_clean"，"feat_noisy"（Decoder の中間特徴．同じ形状）も含む．
        teacher_signals (torch.Tensor): 原画像 x．形状 (B, 3, H, W)．
        objective (str): "clean"（MSE(x,x_hat)），"average"（(MSE(x,x_hat)+MSE(x,x_tilde))/2），
            "flip"（MSE(x,x_tilde)），または "weighted"（w MSE(x,x_hat) + (1-w) MSE(x,x_tilde)，order_011 の C13）．
        clean_weight (float): objective="weighted" の w．
        distill_lambda (float): λ_distill．正なら distill_loss（C9）を加える．
    Returns:
        torch.Tensor: スカラーの損失（全画素平均．画像サイズが揃うためデータあたり平均と一致する）．
    """
    if objective == "flip":
        loss = F.mse_loss(outputs["x_tilde"], teacher_signals)
    elif objective == "clean":
        loss = F.mse_loss(outputs["x_hat"], teacher_signals)
    elif objective == "average":
        loss = (F.mse_loss(outputs["x_hat"], teacher_signals) + F.mse_loss(outputs["x_tilde"], teacher_signals)) / 2
    elif objective == "weighted":
        loss = (clean_weight * F.mse_loss(outputs["x_hat"], teacher_signals)
                + (1 - clean_weight) * F.mse_loss(outputs["x_tilde"], teacher_signals))
    else:
        raise ValueError(f"未知の objective: {objective}")
    if distill_lambda > 0:
        loss = loss + distill_lambda * distill_loss(outputs["feat_noisy"], outputs["feat_clean"])
    return loss


def distill_loss(feat_noisy, feat_clean):
    """クリーン経路を教師とする自己蒸留の損失（order_011 の C9）．

    L_distill = (1/N) ||φ(z⊕m) - sg[φ(z)]||_2^2．N は特徴の要素数（バッチ・チャネル・空間の全要素の平均）．
    教師側（クリーン特徴）のみ勾配を止める．

    Args:
        feat_noisy (torch.Tensor): 反転経路の中間特徴 φ(z⊕m)．形状 (B, C', h', w')．
        feat_clean (torch.Tensor): クリーン経路の中間特徴 φ(z)．feat_noisy と同じ形状．
    Returns:
        torch.Tensor: スカラーの損失．
    """
    return F.mse_loss(feat_noisy, feat_clean.detach())


def metrics_func(outputs, teacher_signals):
    """復元品質の指標をミニバッチ平均で計算する．

    Args:
        outputs (dict[str, torch.Tensor]): "x_hat"，"x_tilde"（いずれも (B,3,H,W)）．
        teacher_signals (torch.Tensor): 原画像．形状 (B, 3, H, W)．
    Returns:
        dict[str, float]: mse_clean, mse_flip, psnr_clean, psnr_flip, mse_hat_tilde（各画像の値の平均）．
    """
    x, x_hat, x_tilde = teacher_signals, outputs["x_hat"], outputs["x_tilde"]
    mse_clean, mse_flip = per_image_mse(x_hat, x), per_image_mse(x_tilde, x)
    return {
        "mse_clean": mse_clean.mean().item(),
        "mse_flip": mse_flip.mean().item(),
        "psnr_clean": psnr_from_mse(mse_clean).mean().item(),
        "psnr_flip": psnr_from_mse(mse_flip).mean().item(),
        "mse_hat_tilde": per_image_mse(x_hat, x_tilde).mean().item(),
    }


def _grad_norm(module):
    """モジュール内パラメータ勾配の L2 ノルム（クリップ前）を返す．

    Args:
        module (nn.Module): 対象モジュール．
    Returns:
        float: 勾配ノルム．勾配が無い場合は 0．
    """
    norms = [p.grad.detach().norm() for p in module.parameters() if p.grad is not None]
    return torch.stack(norms).norm().item() if norms else 0.0


def _forward_paths(model, inputs, flip_grad, ber, generator, bsc_grad, distill_layer=None):
    """クリーン経路と反転経路を順伝播する．

    distill_layer が None なら従来どおり model(inputs) と model.decode を用いる（乱数の消費順も従来と同じ）．
    整数なら decode_with_features で同じ計算を行い，その層の中間特徴も返す（復元画像は同一）．

    Args:
        model (CAE): モデル．
        inputs (torch.Tensor): 入力画像．形状 (B, 3, H, W)．
        flip_grad (bool): 反転経路に勾配を流すか．
        ber (float): BER．
        generator (torch.Generator | None): 反転マスクの乱数生成器．
        bsc_grad (str): BSC の逆伝播の方式．
        distill_layer (int | None): 中間特徴を取り出す Decoder の添字．
    Returns:
        tuple[dict[str, torch.Tensor], torch.Tensor | None]: outputs（x_hat，x_tilde，必要なら feat_clean，feat_noisy），
            反転マスク（BER = 0 なら None）．
    """
    outputs = {}
    if distill_layer is None:
        x_hat, _, z_hat = model(inputs)
    else:
        _, z_hat = model.encode(inputs)
        x_hat, outputs["feat_clean"] = model.decode_with_features(z_hat, distill_layer)
    outputs["x_hat"] = x_hat
    with torch.set_grad_enabled(flip_grad):
        z_in = z_hat if flip_grad else z_hat.detach()
        mask = sample_flip_mask(z_in, ber, generator) if ber > 0 else None  # bsc と同じ乱数消費
        z_tilde = flip_bits(z_in, mask, bsc_grad) if mask is not None else z_in
        if distill_layer is None:
            outputs["x_tilde"] = decode_with_ber(model, z_tilde, ber)  # C10 には設定 BER を与える．CAE は従来どおり
        else:
            outputs["x_tilde"], outputs["feat_noisy"] = model.decode_with_features(z_tilde, distill_layer)
    return outputs, mask


def iteration(model, inputs, teacher_signals, optimizer=None, objective="clean", ber=0.0,
              grad_clip=1.0, generator=None, bsc_grad="abs", clean_weight=0.5, distill_lambda=0.0,
              distill_layer=None):
    """1 ミニバッチを学習または検証する．

    BFR-CAE（objective="average" / "flip"）では反転経路 x_tilde = D(BSC(z_hat)) を勾配付きで計算する．
    CAE（objective="clean"）では反転経路を記録用に勾配なしで計算する．
    目的関数によらず，クリーン経路と反転経路の両方の指標を返す．

    Args:
        model (CAE): モデル．
        inputs (torch.Tensor): 入力画像．形状 (B, 3, H, W)．
        teacher_signals (torch.Tensor): 教師信号（入力と同一の画像）．形状 (B, 3, H, W)．
        optimizer (torch.optim.Optimizer | None): None でなければパラメータを更新する．
        objective (str): "clean" または "average"．
        ber (float): このミニバッチで用いる BER．
        grad_clip (float): 勾配クリップの最大ノルム．
        generator (torch.Generator | None): 反転マスクの乱数生成器．None なら大域乱数．
        bsc_grad (str): BSC の逆伝播の方式（"abs" または "xor"）．
        clean_weight (float): objective="weighted"（C13）のクリーン項の重み w．
        distill_lambda (float): 自己蒸留（C9）の係数 λ_distill．
        distill_layer (int | None): 中間特徴を取り出す Decoder の添字．None なら特徴を計算しない（従来どおり）．
            整数なら λ_distill = 0 の手法でも特徴距離 mse_distill と L_B0（loss_b0）を記録する．
    Returns:
        dict[str, float]: loss，各指標，ber，fp_mask_ones（反転ビット数），（学習時のみ）クリップ前の勾配ノルム．
            distill_layer 指定時は loss_b0，mse_distill も含む．
    """
    if distill_lambda > 0 and distill_layer is None:
        raise ValueError("distill_lambda > 0 には distill_layer の指定が必要である")
    with torch.set_grad_enabled(optimizer is not None):
        flip_grad = optimizer is not None and objective in ("average", "flip", "weighted")
        outputs, mask = _forward_paths(model, inputs, flip_grad, ber, generator, bsc_grad, distill_layer)
        loss = loss_func(outputs, teacher_signals, objective, clean_weight, distill_lambda)
    if not torch.isfinite(loss):
        raise RuntimeError(f"損失が有限でない: {loss.item()}")

    result = {"loss": loss.item(), "ber": float(ber),
              "fp_mask_ones": float(mask.sum().item()) if mask is not None else 0.0}
    if distill_layer is not None:
        with torch.no_grad():
            result["loss_b0"] = loss_func(outputs, teacher_signals, "average").item()
            result["mse_distill"] = distill_loss(outputs["feat_noisy"], outputs["feat_clean"]).item()
    if optimizer is not None:
        optimizer.zero_grad()
        loss.backward()
        result["grad_norm_encoder"] = _grad_norm(model.encoder)
        result["grad_norm_decoder"] = _grad_norm(model.decoder)
        if hasattr(model, "film"):
            result["grad_norm_film"] = _grad_norm(model.film)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()
    with torch.no_grad():
        result.update(metrics_func(outputs, teacher_signals))
    return result


def _batch_ber(hp, training, ber_rng):
    """ミニバッチで用いる BER を決める．

    Args:
        hp (dict): train_ber_max, ber_sampling を含むハイパーパラメータ．
        training (bool): 学習時か否か．検証時は常に train_ber_max（参照実装の TEST_BER と同じ）．
        ber_rng (np.random.Generator): 一様抽出用の乱数生成器．
    Returns:
        float: BER．
    """
    if training and hp["ber_sampling"] == "uniform":
        return float(ber_rng.uniform(0.0, hp["train_ber_max"]))
    if training and hp["ber_sampling"] == "discrete":  # order_012：候補から一様抽出（p = 0 を含む）
        values = hp["train_ber_values"]
        return float(values[int(ber_rng.integers(len(values)))])
    return float(hp["train_ber_max"])


def epoch(model, dataloader, optimizer=None, hp=None, ber_rng=None, mask_gen=None):
    """データローダの全データを学習または検証する．

    検証時は val_mask_seed で初期化した乱数生成器を毎回用いるため，全エポック・全モデルで同じ反転マスク列となる．
    学習時は mask_gen（None なら大域乱数）から反転マスクを生成する．
    fp_* の値はデータあたりの平均ではなくエポック内の総和を返す（手法間の対応確認用）．

    Args:
        model (CAE): モデル．
        dataloader (DataLoader): 画像 (B,3,H,W) を返すデータローダ．
        optimizer (torch.optim.Optimizer | None): None なら検証．
        hp (dict): ハイパーパラメータ（objective, ber_sampling, train_ber_max, grad_clip, val_mask_seed）．
        ber_rng (np.random.Generator | None): 学習時の BER 一様抽出用乱数生成器．
        mask_gen (torch.Generator | None): 学習時の反転マスクの乱数生成器．
    Returns:
        dict[str, float]: 1 データあたりの平均値（fp_* は総和）．
    """
    device = next(model.parameters()).device
    training = optimizer is not None
    model.train(training)
    generator = mask_gen if training else torch.Generator(device=device).manual_seed(hp["val_mask_seed"])
    totals, count = {"fp_data": 0.0}, 0
    bar = tqdm(dataloader, leave=False, desc="train" if training else "val")
    for x in bar:
        x = x.to(device, non_blocking=True)
        ber = _batch_ber(hp, training, ber_rng)
        values = iteration(model, x, x, optimizer, hp["objective"], ber, hp["grad_clip"], generator,
                           hp.get("bsc_grad", "abs"), hp.get("clean_weight", 0.5), hp.get("distill_lambda", 0.0),
                           hp.get("distill_layer"))
        values["fp_data"] = x.double().sum().item()
        n = x.size(0)
        for k, v in values.items():
            totals[k] = totals.get(k, 0.0) + (v if k in FP_KEYS else v * n)
        count += n
        bar.set_postfix(loss=totals["loss"] / count, psnr=totals["psnr_clean"] / count)
    return {k: (v if k in FP_KEYS else v / count) for k, v in totals.items()}


def validate(model, val_loader, hp):
    """DIV2K Validation で検証する．val_bers があれば各 BER で検証し，全指標を BER 間で単純平均する（order_012）．

    各 BER の検証は epoch（検証）と同じく val_mask_seed で初期化した生成器を用いるため，全エポック・全モデルで同一のマスクとなる．
    C10 の反転経路には各検証 BER（設定値）を与える．

    Args:
        model (CAE): モデル．
        val_loader (DataLoader): 検証データローダ．
        hp (dict): ハイパーパラメータ（val_bers が無ければ従来どおり train_ber_max の 1 点で検証）．
    Returns:
        dict[str, float]: 指標の BER 平均（"loss" は B0 形式の検証損失の平均）と，BER ごとの値（キー "b{BER}_{指標}"）．
    """
    if not hp.get("val_bers"):
        return epoch(model, val_loader, None, hp)
    per = {b: epoch(model, val_loader, None, {**hp, "train_ber_max": b}) for b in hp["val_bers"]}
    first = per[hp["val_bers"][0]]
    res = {k: float(np.mean([r[k] for r in per.values()])) for k in first}
    for b, r in per.items():
        res.update({f"b{b:g}_{k}": r[k] for k in LOG_KEYS})
    return res


def _rng_state(train_loader, ber_rng, mask_gen=None):
    """学習の再開に必要な乱数状態を収集する．"""
    state = {
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "loader": train_loader.generator.get_state(),
        "ber": ber_rng.bit_generator.state,
    }
    if mask_gen is not None:
        state["train_mask"] = mask_gen.get_state()
    return state


def _restore_rng(state, train_loader, ber_rng, mask_gen=None):
    """_rng_state で保存した乱数状態を復元する．"""
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])
    train_loader.generator.set_state(state["loader"])
    ber_rng.bit_generator.state = state["ber"]
    if mask_gen is not None:
        mask_gen.set_state(state["train_mask"])


def _make_mask_gen(hp, seed, device):
    """学習用の反転マスク生成器を返す（train_mask_rng="dedicated" のときのみ．それ以外は None = 大域乱数）．

    Args:
        hp (dict): ハイパーパラメータ．
        seed (int): 乱数シード．
        device (str): デバイス．
    Returns:
        torch.Generator | None: 反転マスクの乱数生成器．
    """
    if hp.get("train_mask_rng", "global") != "dedicated":
        return None
    return torch.Generator(device=device).manual_seed(seed * 1_000_003 + TRAIN_MASK_SEED_OFFSET)


def _with_fp(hp):
    """手法間の対応確認用の指標をログに含めるか（専用マスク生成器を使う手法のみ）．"""
    return hp.get("train_mask_rng", "global") == "dedicated"


def _log_names(hp=None):
    """ResultLogger に登録する指標名の一覧を返す．"""
    names = ["epoch", "lr", "time_sec"]
    names += [f"train_{k}" for k in LOG_KEYS + GRAD_KEYS]
    names += [f"val_{k}" for k in LOG_KEYS]
    if hp is not None and hp.get("distill_layer") is not None:
        names += [f"{s}_{k}" for s in ("train", "val") for k in DISTILL_KEYS]
    if hp is not None and _with_fp(hp):
        names += [f"train_{k}" for k in FP_KEYS]
    if hp is not None and hp.get("model") == "ber_cond":
        names += ["train_grad_norm_film"]
    if hp is not None and hp.get("val_bers"):
        names += [f"val_b{b:g}_{k}" for b in hp["val_bers"] for k in LOG_KEYS]
    return names


def _log_row(ep, lr, elapsed, train_res, val_res, hp=None):
    """1 エポック分の記録値を _log_names の順に並べる．"""
    row = [ep, lr, elapsed]
    row += [train_res.get(k) for k in LOG_KEYS + GRAD_KEYS]
    row += [val_res.get(k) for k in LOG_KEYS]
    if hp is not None and hp.get("distill_layer") is not None:
        row += [res.get(k) for res in (train_res, val_res) for k in DISTILL_KEYS]
    if hp is not None and _with_fp(hp):
        row += [train_res.get(k) for k in FP_KEYS]
    if hp is not None and hp.get("model") == "ber_cond":
        row += [train_res.get("grad_norm_film")]
    if hp is not None and hp.get("val_bers"):
        row += [val_res.get(f"b{b:g}_{k}") for b in hp["val_bers"] for k in LOG_KEYS]
    return row


def _make_optimizer(model, hp):
    """Adam と ReduceLROnPlateau を構築する．"""
    optimizer = torch.optim.Adam(model.parameters(), lr=hp["lr"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=hp["scheduler_factor"], patience=hp["scheduler_patience"])
    return optimizer, scheduler


def _save_checkpoint(path, model, optimizer, scheduler, ep, best, rng):
    """最終エポックの重み・最適化手法・スケジューラ・best の情報・乱数状態を保存する．"""
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "epoch": ep, "best_val_loss": best["loss"],
                "best_epoch": best["epoch"], "protocol": PROTOCOL, "rng": rng}, path)


def _split_summary(loader):
    """データローダのデータセットの枚数と先頭・末尾のファイル名を返す（config.json 記録用）．"""
    files = getattr(loader.dataset, "files", None)
    if files is None:
        return {"num_images": len(loader.dataset), "source": type(loader.dataset).__name__}
    return {"num_images": len(files), "dir": str(Path(files[0]).parent),
            "first": Path(files[0]).name, "last": Path(files[-1]).name}


def _run_signature(hp):
    """同一 run とみなす設定（エポック数と num_workers を除く）を返す．"""
    sig = {k: v for k, v in hp.items() if k not in ("epochs",)}
    sig["data"] = {k: v for k, v in hp["data"].items() if k != "num_workers"}
    return json.loads(json.dumps(sig))


def _run_history(cfg_path):
    """既存の config.json から学習の実行履歴を取り出す（履歴が無い旧形式は 1 件目として復元する）．

    Args:
        cfg_path (Path): config.json のパス．
    Returns:
        list[dict]: 実行ごとの requested_epochs，resumed_from_epoch，git，started_at．
    """
    if not cfg_path.exists():
        return []
    old = json.load(open(cfg_path))
    if "run_history" in old:
        return old["run_history"]
    return [{"requested_epochs": old.get("epochs"), "resumed_from_epoch": None, "git": old.get("git"),
             "started_at": None}]


def git_info():
    """実行時のコードの Git コミット識別子と，コミットされていない変更の一覧を返す．

    Returns:
        dict: {"commit": str | None, "dirty_files": list[str]}（programs/ と tests/ 配下の未コミット変更）．
    """
    def run(*args):
        return subprocess.run(["git", "-C", str(PROJECT_ROOT), *args], capture_output=True, text=True).stdout
    commit = run("rev-parse", "HEAD").strip() or None
    dirty = [line[3:] for line in run("status", "--porcelain", "--", "programs", "tests").splitlines()]
    return {"commit": commit, "dirty_files": dirty}


def _check_protocol(target_dir, hp):
    """既存の run ディレクトリが別プロトコル・別設定の結果なら上書きを拒否する．

    Args:
        target_dir (Path): run ディレクトリ．
        hp (dict): 今回のハイパーパラメータ．
    Returns:
        None
    """
    cfg_path = target_dir / "config.json"
    if not cfg_path.exists():
        return
    old = json.load(open(cfg_path))
    if old.get("protocol") != PROTOCOL:
        raise RuntimeError(f"{target_dir} は別プロトコル（{old.get('protocol', 'legacy_kodak_val')}）の結果であり上書きしない．")
    old_sig = {k: old.get(k) for k in _run_signature(hp)}
    old_sig["data"] = {k: old.get("data", {}).get(k) for k in _run_signature(hp)["data"]}
    if old_sig != _run_signature(hp):
        raise RuntimeError(f"{target_dir} の既存設定と今回の設定が異なるため上書きしない．")


def train(target_dir, ModelClass, load_dataloader, epochs, batch_size, seed=0, hp=None, save_epochs=()):
    """モデルを学習し，ログ・重みを target_dir に保存する．

    既に epochs 以上学習済みならスキップし，未満なら last_checkpoint.pth から再開する．
    再開時は重み・Adam・ReduceLROnPlateau・乱数状態（torch，CUDA，DataLoader の generator，BER 抽出）を復元する．
    ただし DataLoader の永続ワーカー内部の乱数状態は保存できないため，num_workers > 0 の場合，再開後のデータ拡張の
    実現値は中断しなかった場合と異なる（同じチェックポイントからの再開は決定論的）．

    Args:
        target_dir (str | Path): 保存先ディレクトリ．
        ModelClass (type[nn.Module]): モデルクラス．
        load_dataloader (Callable): load_dataloader(seed, batch_size, cfg) -> (train, val)．
        epochs (int): 総エポック数．
        batch_size (int): ミニバッチサイズ．
        seed (int): 乱数シード．
        hp (dict): ハイパーパラメータ（METHODS の内容，latent_channels，lr，train_ber_max，data 等）．
        save_epochs (Iterable[int]): last_checkpoint.pth と同じ内容を checkpoint_epoch{NNN}.pth として残すエポック．
    Returns:
        None
    """
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    _check_protocol(target_dir, hp)
    log_path, ckpt_path = target_dir / "log.json", target_dir / "last_checkpoint.pth"
    resumed_from = torch.load(ckpt_path, weights_only=False)["epoch"] if ckpt_path.exists() else None
    if resumed_from is not None and resumed_from >= epochs:
        print(f"[skip] 学習済み: {target_dir}")
        return

    monitor = hp.get("scheduler_monitor", "loss")  # ReduceLROnPlateau と best の選択に用いる検証の指標
    train_loader, val_loader = load_dataloader(seed, batch_size, hp["data"])
    model = load_model(ModelClass, seed=seed, **model_spec(hp)[1])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    optimizer, scheduler = _make_optimizer(model, hp)
    ber_rng = np.random.default_rng(seed)
    mask_gen = _make_mask_gen(hp, seed, device)
    history = _run_history(target_dir / "config.json")
    history.append({"requested_epochs": epochs, "resumed_from_epoch": resumed_from, "git": git_info(),
                    "started_at": time.strftime("%Y-%m-%d %H:%M:%S")})
    with open(target_dir / "config.json", "w") as f:
        json.dump({**hp, "protocol": PROTOCOL, "epochs": epochs, "batch_size": batch_size, "seed": seed,
                   "device": device, "torch": torch.__version__, "git": git_info(), "run_history": history,
                   "data_split": {"train": _split_summary(train_loader), "valid": _split_summary(val_loader),
                                  "test": "Kodak（evaluate.py でのみ使用）"}},
                  f, indent=4, ensure_ascii=False)

    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)  # 乱数状態は CPU テンソルのまま復元する
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        _restore_rng(ckpt["rng"], train_loader, ber_rng, mask_gen)
        start, best = ckpt["epoch"] + 1, {"loss": ckpt["best_val_loss"], "epoch": ckpt["best_epoch"]}
        logger = ResultLogger(str(log_path))
        logger.history = {k: v[:start] for k, v in logger.history.items()}
        print(f"[resume] epoch {ckpt['epoch']} から再開: {target_dir}")
    else:
        logger = ResultLogger()
        logger.set_names(*_log_names(hp))
        with torch.no_grad():
            train_res = epoch(model, train_loader, None, hp)
            val_res = validate(model, val_loader, hp)
        logger(*_log_row(0, hp["lr"], 0.0, train_res, val_res, hp))
        start, best = 1, {"loss": val_res[monitor], "epoch": 0}
        torch.save(model.state_dict(), target_dir / "best_model.pth")

    for ep in range(start, epochs + 1):
        t0 = time.time()
        train_res = epoch(model, train_loader, optimizer, hp, ber_rng, mask_gen)
        with torch.no_grad():
            val_res = validate(model, val_loader, hp)
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_res[monitor])
        logger(*_log_row(ep, lr, time.time() - t0, train_res, val_res, hp))
        print(f"[{hp['method']} s{seed}] epoch {ep:03d}/{epochs} | train loss {train_res['loss']:.6f} | val loss {val_res['loss']:.6f} | "
              f"val PSNR clean {val_res['psnr_clean']:.2f} flip {val_res['psnr_flip']:.2f} | lr {lr:.2e}")
        if val_res[monitor] < best["loss"]:  # best の選択は DIV2K Validation の損失（monitor）のみに基づく
            best = {"loss": val_res[monitor], "epoch": ep}
            torch.save(model.state_dict(), target_dir / "best_model.pth")
        _save_checkpoint(ckpt_path, model, optimizer, scheduler, ep, best,
                         _rng_state(train_loader, ber_rng, mask_gen))
        if ep in save_epochs:
            shutil.copyfile(ckpt_path, target_dir / f"checkpoint_epoch{ep:03d}.pth")
        logger.save(str(log_path))
    logger.save(str(log_path))


def validate_checkpoint(run_dir, which="last", num_workers=0):
    """保存済みチェックポイントを DIV2K Validation で再評価する（学習時の検証値の再現確認用）．

    Args:
        run_dir (str | Path): train の出力ディレクトリ（config.json を含む）．
        which (str): "last"（last_checkpoint.pth）または "best"（best_model.pth）．
        num_workers (int): 検証データローダのワーカー数．
    Returns:
        dict[str, float]: epoch 関数（検証）の戻り値．
    """
    run_dir = Path(run_dir)
    cfg = json.load(open(run_dir / "config.json"))
    weight = run_dir / ("last_checkpoint.pth" if which == "last" else "best_model.pth")
    _, val_loader = load_dataloader(cfg["seed"], cfg["batch_size"], {**cfg["data"], "num_workers": num_workers})
    ModelClass, kwargs = model_spec(cfg)
    model = load_model(ModelClass, weight, seed=cfg["seed"], **kwargs)
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    with torch.no_grad():
        return validate(model, val_loader, cfg)


def hparam_dirname(latent_channels, lr, train_ber_max, batch_size, method_param=None):
    """ハイパーパラメータからディレクトリ名を作る．

    Args:
        latent_channels (int): 潜在チャネル数．
        lr (float): 学習率．
        train_ber_max (float): 学習 BER．
        batch_size (int): バッチサイズ．
        method_param (tuple[str, float] | None): 手法固有のハイパーパラメータ（接頭辞，値）．例: ("lam", 0.1)．
    Returns:
        str: 例 "lc128_lr0.0001_ber0.05_bs32"，"lc128_lr0.0001_ber0.05_bs32_lam0.1"．
    """
    name = f"lc{latent_channels}_lr{lr:g}_ber{train_ber_max:g}_bs{batch_size}"
    return name if method_param is None else f"{name}_{method_param[0]}{method_param[1]:g}"


def method_variants(method, space):
    """手法固有のハイパーパラメータの候補を展開する（order_011 の C9 の λ_distill，C13 の w）．

    Args:
        method (str): 手法名．
        space (dict): 探索空間（"method_values": {手法名: 値のリスト} を含みうる）．
    Returns:
        list[tuple[dict, tuple[str, float] | None]]: (hp に上書きする辞書，hparam_dirname の method_param) のリスト．
    """
    if method not in METHOD_PARAMS:
        return [({}, None)]
    key, prefix = METHOD_PARAMS[method]
    values = space.get("method_values", {}).get(method)
    if not values:
        raise ValueError(f"{method} には method_values で {key} の候補を指定する")
    return [({key: v}, (prefix, v)) for v in values]


def _merge(base, override):
    """辞書を再帰的に上書きマージする．"""
    out = dict(base)
    for k, v in override.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def parse_args(argv=None):
    """CLI 引数を解析し，探索空間と共通設定を返す．

    Args:
        argv (list[str] | None): 引数リスト．None なら sys.argv．
    Returns:
        tuple[dict, dict, Path]: 探索空間，共通設定，出力ルート．
    """
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=str, help="SEARCH_SPACE / DEFAULTS を上書きする JSON")
    p.add_argument("--preset", choices=list(PRESETS), help="train.py 内に定義した実験条件（order_011 以降）")
    p.add_argument("--methods", nargs="+", choices=list(METHODS))
    p.add_argument("--latent-channels", nargs="+", type=int)
    p.add_argument("--lr", nargs="+", type=float)
    p.add_argument("--train-ber-max", nargs="+", type=float)
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--data-source", choices=["div2k", "synthetic"])
    p.add_argument("--div2k-train-dir", type=str, help="DIV2K 公式 Train HR（0001-0800.png）のディレクトリ")
    p.add_argument("--div2k-valid-dir", type=str, help="DIV2K 公式 Validation HR（0801-0900.png）のディレクトリ")
    p.add_argument("--val-crop", type=int, help="検証画像の中央切り出しサイズ（省略時は 8 の倍数となる最大サイズ）")
    p.add_argument("--train-limit", type=int)
    p.add_argument("--val-limit", type=int)
    p.add_argument("--num-workers", type=int)
    p.add_argument("--output-root", type=str, help=f"出力ルート（省略時は preset の値，無ければ outputs/{EXPERIMENT}）")
    p.add_argument("--parallel", type=int, default=1, help="同時に学習する条件数（プロセス数）")
    p.add_argument("--save-epochs", nargs="*", type=int, default=[], help="完全なチェックポイントを残すエポック")
    a = p.parse_args(argv)

    space, common = dict(SEARCH_SPACE), _merge(DEFAULTS, {})
    root = PROJECT_ROOT / "outputs" / EXPERIMENT
    if a.preset:
        space.update(PRESETS[a.preset]["search_space"])
        common = _merge(common, PRESETS[a.preset]["common"])
        root = PROJECT_ROOT / "outputs" / PRESETS[a.preset]["output_root"]
    if a.config:
        cfg = json.load(open(a.config))
        space.update(cfg.get("search_space", {}))
        common = _merge(common, cfg.get("common", {}))
    for key in ["methods", "latent_channels", "lr", "train_ber_max", "seeds"]:
        if getattr(a, key) is not None:
            space[key] = getattr(a, key)
    for key in ["epochs", "batch_size"]:
        if getattr(a, key) is not None:
            common[key] = getattr(a, key)
    for key in ["data_source", "div2k_train_dir", "div2k_valid_dir", "train_limit", "val_limit", "val_crop",
                "num_workers"]:
        if getattr(a, key) is not None:
            common["data"][key] = getattr(a, key)
    root = Path(a.output_root) if a.output_root else root
    return space, common, root, a.parallel, tuple(a.save_epochs)


def _run_job(job):
    """1 条件を学習する（並列実行時の子プロセスの入口）．

    Args:
        job (tuple): (target_dir, epochs, batch_size, seed, hp, save_epochs)．
    Returns:
        str: target_dir．
    """
    target, epochs, batch_size, seed, hp, save_epochs = job
    extra = "".join(f" | {k}={hp[k]:g}" for k in ("distill_lambda", "clean_weight") if k in hp)
    if hp.get("ber_sampling") == "discrete":
        extra += f" | train BER ~ U{{{', '.join(f'{b:g}' for b in hp['train_ber_values'])}}} | val BERs {hp.get('val_bers')}"
    if hp.get("model") == "ber_cond":
        extra += f" | cond_mode={hp['cond_mode']}"
    print(f"===== {hp['method']} | lc={hp['latent_channels']} (bpp={hp['bpp']:g}) | lr={hp['lr']:g} | "
          f"ber_max={hp['train_ber_max']:g}{extra} | seed={seed} =====", flush=True)
    train(target, model_spec(hp)[0], load_dataloader, epochs, batch_size, seed, hp, save_epochs)
    return str(target)


def main(argv=None):
    """探索空間の全組み合わせ x seed について学習を実行する（--parallel で複数プロセスに分配）．"""
    space, common, root, parallel, save_epochs = parse_args(argv)
    grid = itertools.product(space["methods"], space["latent_channels"], space["lr"],
                             space["train_ber_max"], space["seeds"])
    jobs = []
    for method, lc, lr, ber_max, seed in grid:
        for override, method_param in method_variants(method, space):
            hp = {**common, **METHODS[method], "method": method, "latent_channels": lc, "lr": lr,
                  "train_ber_max": ber_max, "bpp": lc / 64, **override}
            name = hparam_dirname(lc, lr, ber_max, common["batch_size"], method_param)
            jobs.append((root / method / name / str(seed), common["epochs"], common["batch_size"], seed, hp,
                         save_epochs))
    if parallel <= 1:
        for job in jobs:
            _run_job(job)
        return
    with ProcessPoolExecutor(max_workers=parallel, mp_context=mp.get_context("spawn")) as pool:
        for done in pool.map(_run_job, jobs):
            print(f"[done] {done}", flush=True)


if __name__ == "__main__":
    main()
