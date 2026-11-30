"""order_010 の予備実験（P1〜P3）に共通する部品：対象モデル，データ，評価用マスク，ビット単位の検出指標．

データの役割（候補の判断に Kodak は用いない）:
    DIV2K Train 0001-0720 : P2 の検出器の学習
    DIV2K Train 0721-0800 : 閾値の選択（P1 の補正の閾値，P2 の F1 最大の閾値）と P2 の学習中の監視
    DIV2K Validation      : P1〜P3 の評価（閾値の選択には用いない）
評価用の反転マスクは evaluate.mask_generator（(mask_seed, BER) ごとに画像順に生成）と同じ仕様で生成する．

検出指標はビット単位で集計し，スコアを NUM_BINS 個の区間に分けた度数から PR / ROC 曲線を求める．
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import DIV2K_TRAIN_DIR, DIV2K_VALID_DIR, PROJECT_ROOT, ImageFiles, div2k_valid_transform, list_div2k  # noqa: E402
from evaluate import mask_generator  # noqa: E402
from model import CAE, load_model  # noqa: E402

OUT_ROOT = PROJECT_ROOT / "outputs" / "ex0015_div2k_bfr_cae_probe"
B0_ROOT = PROJECT_ROOT / "outputs" / "ex0014_div2k_bfr_cae_ep200" / "bfr_cae_fixed_xor"
CAE_ROOT = PROJECT_ROOT / "outputs" / "ex0011_div2k_bfr_cae_div2kval" / "cae" / "lc128_lr0.0001_ber0.1_bs32"
# 対象モデル: ラベル -> (run ディレクトリの親, チェックポイント名)．CAE は P3 の参照（学習 BER = 0）
SOURCES = {
    "b0_ber0.05": (B0_ROOT / "lc128_lr0.0001_ber0.05_bs32", "checkpoint_epoch200.pth"),
    "b0_ber0.1": (B0_ROOT / "lc128_lr0.0001_ber0.1_bs32", "checkpoint_epoch200.pth"),
    "cae_ber0": (CAE_ROOT, "checkpoint_epoch100.pth"),
}
SEEDS = [0, 1, 2]
EVAL_BERS = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1]
DETECTOR_TRAIN_COUNT = 720  # DIV2K Train の先頭 720 枚を P2 の学習に，残り 80 枚を閾値の選択に用いる
NUM_BINS = 10_000


def source_checkpoint(source, seed):
    """対象モデルのチェックポイントのパスを返す．

    Args:
        source (str): SOURCES のラベル．
        seed (int): seed．
    Returns:
        Path: チェックポイントのパス．
    """
    root, name = SOURCES[source]
    return root / str(seed) / name


def load_source_model(source, seed, device):
    """対象モデルを読み込み，評価モードで返す（重みは変更しない）．

    Args:
        source (str): SOURCES のラベル．
        seed (int): seed．
        device (str): デバイス．
    Returns:
        CAE: 学習済みモデル（requires_grad=False）．
    """
    path = source_checkpoint(source, seed)
    cfg = json.load(open(path.parent / "config.json"))
    model = load_model(CAE, path, latent_channels=cfg["latent_channels"]).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def valid_dataset(limit=None, crop=None):
    """DIV2K Validation（公式 100 枚）のデータセット．

    Args:
        limit (int | None): 先頭から用いる枚数．
        crop (int | None): None なら 8 の倍数となる最大の中央切り出し（学習時の検証と同じ），整数なら crop x crop．
    Returns:
        ImageFiles: 各要素は形状 (3, H, W) の画像．
    """
    return ImageFiles(list_div2k(DIV2K_VALID_DIR, "valid", limit), div2k_valid_transform(crop))


def holdout_dataset(crop=512, limit=None):
    """閾値の選択用の DIV2K Train 0721-0800（中央 crop x crop）．

    Args:
        crop (int): 中央切り出しの一辺．
        limit (int | None): 先頭から用いる枚数．
    Returns:
        ImageFiles: 各要素は形状 (3, crop, crop) の画像．
    """
    files = list_div2k(DIV2K_TRAIN_DIR, "train")[DETECTOR_TRAIN_COUNT:]
    return ImageFiles(files[:limit], T.Compose([T.CenterCrop(crop), T.ToTensor()]))


def eval_masks(device, mask_seed, ber):
    """評価用の反転マスク生成器（evaluate.mask_generator と同じ）．BER = 0 では None．"""
    return None if ber <= 0 else mask_generator(device, mask_seed, ber)


def sample_mask(z_hat, ber, gen):
    """反転マスクを生成する（BER = 0 なら全 0．乱数は消費しない）．

    Args:
        z_hat (torch.Tensor): 二値潜在．形状 (1, C, h, w)．
        ber (float): BER．
        gen (torch.Generator | None): eval_masks の生成器．
    Returns:
        torch.Tensor: 反転マスク．形状 (1, C, h, w)，値は 0 / 1．
    """
    if ber <= 0:
        return torch.zeros_like(z_hat)
    return torch.bernoulli(torch.full_like(z_hat, ber), generator=gen)


def psnr(a, b):
    """画素値域 [0,1] の PSNR [dB]（MSE は 1e-10 で下限処理．train.psnr_from_mse と同じ）．"""
    mse = (a - b).pow(2).mean().clamp_min(1e-10)
    return float(10 * torch.log10(1 / mse))


class BinnedDetection:
    """スコア（大きいほど反転らしい）と正解ラベルの度数を区間ごとに集計し，検出指標を計算する．"""

    def __init__(self, num_bins=NUM_BINS, lo=0.0, hi=1.0):
        """
        Args:
            num_bins (int): 区間の数．
            lo (float): スコアの下限．
            hi (float): スコアの上限．
        """
        self.num_bins, self.lo, self.hi = num_bins, lo, hi
        self.pos = np.zeros(num_bins, dtype=np.int64)
        self.neg = np.zeros(num_bins, dtype=np.int64)

    def update(self, score, label):
        """度数を加算する．

        Args:
            score (torch.Tensor): スコア．任意の形状，値は [lo, hi]．
            label (torch.Tensor): 正解（1 = 反転）．score と同じ形状．
        Returns:
            None
        """
        idx = ((score.float() - self.lo) / (self.hi - self.lo) * self.num_bins).long().clamp(0, self.num_bins - 1)
        lab = label.bool()
        self.pos += torch.bincount(idx[lab], minlength=self.num_bins).cpu().numpy()
        self.neg += torch.bincount(idx[~lab], minlength=self.num_bins).cpu().numpy()

    def thresholds(self):
        """各区間の下端（この値以上を陽性と判定する閾値）．"""
        return self.lo + (self.hi - self.lo) * np.arange(self.num_bins) / self.num_bins

    def curve(self):
        """閾値ごとの TP，FP を返す（閾値の昇順，区間の下端以上を陽性と判定）．"""
        tp = np.cumsum(self.pos[::-1])[::-1]
        fp = np.cumsum(self.neg[::-1])[::-1]
        return tp, fp

    def at(self, threshold):
        """閾値 threshold 以上を陽性としたときの指標．

        Args:
            threshold (float): 閾値．
        Returns:
            dict[str, float]: precision, recall, f1, fpr, predicted_positive_rate．
        """
        k = int(np.clip(np.ceil((threshold - self.lo) / (self.hi - self.lo) * self.num_bins - 1e-9), 0, self.num_bins))
        tp = int(self.pos[k:].sum())
        fp = int(self.neg[k:].sum())
        return self._metrics(tp, fp)

    def _metrics(self, tp, fp):
        """TP，FP から指標を計算する（陽性が無い場合の precision は NaN）．"""
        p, n = int(self.pos.sum()), int(self.neg.sum())
        prec = tp / (tp + fp) if tp + fp > 0 else float("nan")
        rec = tp / p if p > 0 else float("nan")
        f1 = 2 * prec * rec / (prec + rec) if tp > 0 else 0.0
        return {"precision": prec, "recall": rec, "f1": f1, "fpr": fp / n if n > 0 else float("nan"),
                "predicted_positive_rate": (tp + fp) / (p + n)}

    def best_f1(self):
        """F1 が最大となる閾値とその指標（閾値の選択用．選んだデータでの値は独立な検証ではない）．"""
        tp, fp = self.curve()
        p = self.pos.sum()
        f1 = 2 * tp / np.maximum(tp + fp + p, 1)
        k = int(np.argmax(f1))
        return {"threshold": float(self.thresholds()[k]), **self._metrics(int(tp[k]), int(fp[k]))}

    def summary(self):
        """閾値に依存しない指標：陽性率，PR-AUC（平均適合率），ROC-AUC．

        Returns:
            dict[str, float]: num_bits, positive_rate, pr_auc, roc_auc．陽性または陰性が無い場合 AUC は NaN．
        """
        p, n = int(self.pos.sum()), int(self.neg.sum())
        out = {"num_bits": p + n, "num_positive": p, "positive_rate": p / (p + n) if p + n else float("nan")}
        if p == 0 or n == 0:
            return {**out, "pr_auc": float("nan"), "roc_auc": float("nan")}
        tp, fp = self.curve()
        tp, fp = np.append(tp, 0), np.append(fp, 0)  # 閾値の昇順．末尾に「全て陰性」の点を追加
        rec, fpr = tp / p, fp / n
        prec = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 1.0)
        out["pr_auc"] = float(np.sum((rec[:-1] - rec[1:]) * prec[:-1]))
        out["roc_auc"] = float(np.sum((fpr[:-1] - fpr[1:]) * (rec[:-1] + rec[1:]) / 2))
        return out

    def state(self):
        """度数を JSON 化可能な形で返す（再集計用）．"""
        return {"num_bins": self.num_bins, "lo": self.lo, "hi": self.hi,
                "pos": self.pos.tolist(), "neg": self.neg.tolist()}
