"""order_013：シンプルな畳み込み Autoencoder（通常 AE / 二値 CAE）の定義．

計算仕様:
    Encoder : x (B,3,H,W) -> Conv(3→32,k4,s2,p1)+ReLU -> Conv(32→64,k4,s2,p1)+ReLU -> Conv(64→128,k4,s2,p1)
              -> 出力層（手法別）．出力形状 (B,128,H/8,W/8)
              通常 AE  : 恒等写像（z ∈ ℝ^128）
              二値 CAE : Sigmoid -> Q(t) = 1[t >= 0.5]（逆伝播は恒等勾配の STE）
    Decoder : ConvT(128→64,k4,s2,p1)+ReLU -> ConvT(64→32,k4,s2,p1)+ReLU -> ConvT(32→3,k4,s2,p1)+Sigmoid
              出力形状 (B,3,H,W)，値域 (0,1)
Residual Block，PixelShuffle，GroupNorm は用いない．BP-AE は通常 AE の Encoder / Decoder を固定して共有する（patterns.py）．
"""

import importlib.util
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".ai", "ai-dev-kit", "src"))
from machine_learning_utils import set_seed  # noqa: E402

LATENT_CHANNELS = 128
DOWNSAMPLE = 8
MODES = ("real", "binary")
EX001_DIR = Path(__file__).resolve().parents[1] / "ex001_div2k_bfr_cae"


class _BinarizeSTE(torch.autograd.Function):
    """閾値 0.5 の二値化．逆伝播は恒等勾配（Straight-Through Estimator）．"""

    @staticmethod
    def forward(ctx, t):
        return (t >= 0.5).to(t.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output


def binarize(t):
    """Q(t) = 1[t >= 0.5] を STE 付きで適用する．

    Args:
        t (torch.Tensor): Sigmoid 後の値．任意の形状，値域 (0,1)．
    Returns:
        torch.Tensor: 0 / 1 の二値．t と同じ形状．
    """
    return _BinarizeSTE.apply(t)


def encoder_layers(latent_channels=LATENT_CHANNELS):
    """Encoder の畳み込み層（出力層の活性化を除く）を返す．

    Args:
        latent_channels (int): 潜在チャネル数 D．
    Returns:
        nn.Sequential: x (B,3,H,W) -> (B,D,H/8,W/8)．
    """
    return nn.Sequential(
        nn.Conv2d(3, 32, 4, 2, 1), nn.ReLU(),
        nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(),
        nn.Conv2d(64, latent_channels, 4, 2, 1),
    )


def decoder_layers(latent_channels=LATENT_CHANNELS):
    """Decoder を返す．

    Args:
        latent_channels (int): 潜在チャネル数 D．
    Returns:
        nn.Sequential: (B,D,H/8,W/8) -> x̂ (B,3,H,W)，値域 (0,1)．
    """
    return nn.Sequential(
        nn.ConvTranspose2d(latent_channels, 64, 4, 2, 1), nn.ReLU(),
        nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),
        nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Sigmoid(),
    )


class SimpleAE(nn.Module):
    """シンプルな畳み込み Autoencoder．mode="real" が通常 AE，mode="binary" が二値 CAE．"""

    def __init__(self, mode="real", latent_channels=LATENT_CHANNELS):
        """
        Args:
            mode (str): "real"（出力層は恒等写像）または "binary"（Sigmoid -> 閾値 0.5 の二値化，STE）．
            latent_channels (int): 潜在チャネル数 D．
        """
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"未知の mode: {mode}")
        self.mode = mode
        self.latent_channels = latent_channels
        self.encoder = encoder_layers(latent_channels)
        self.decoder = decoder_layers(latent_channels)

    def encode(self, x):
        """画像を潜在表現に変換する．

        Args:
            x (torch.Tensor): 入力画像．形状 (B,3,H,W)，H, W は 8 の倍数．
        Returns:
            torch.Tensor: 潜在．形状 (B,D,H/8,W/8)．real は実数，binary は 0 / 1．
        """
        h = self.encoder(x)
        if self.mode == "binary":
            return binarize(torch.sigmoid(h))
        return h

    def decode(self, z):
        """潜在から画像を復元する．

        Args:
            z (torch.Tensor): 潜在．形状 (B,D,h,w)．
        Returns:
            torch.Tensor: 復元画像．形状 (B,3,8h,8w)，値域 (0,1)．
        """
        return self.decoder(z)

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): 入力画像．形状 (B,3,H,W)．
        Returns:
            tuple[torch.Tensor, torch.Tensor]: 復元画像 (B,3,H,W)，潜在 (B,D,H/8,W/8)．
        """
        z = self.encode(x)
        return self.decode(z), z


def load_model(ModelClass, weight_path=None, seed=0, **model_kwargs):
    """モデルをインスタンス化し，必要に応じて重みを読み込む．

    Args:
        ModelClass (type[nn.Module]): モデルクラス．
        weight_path (str | None): 重みファイル．state_dict 単体またはチェックポイント辞書（"model" キー）．
        seed (int): パラメータ初期化の乱数シード．
        **model_kwargs: ModelClass へのキーワード引数（例: mode）．
    Returns:
        nn.Module: モデル．
    """
    set_seed(seed)
    model = ModelClass(**model_kwargs)
    if weight_path is not None:
        state = torch.load(weight_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"] if "model" in state else state)
    return model


def count_parameters(model):
    """学習可能パラメータ数を返す．

    Args:
        model (nn.Module): モデル．
    Returns:
        int: パラメータ数．
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def import_ex001(name):
    """ex001 のモジュール（data / model）を別名で読み取り専用に読み込む（ex002 の同名モジュールとの衝突を避ける）．

    Args:
        name (str): "data" または "model"．
    Returns:
        module: ex001 のモジュール（sys.modules には "ex001_{name}" として登録する）．
    """
    key = f"ex001_{name}"
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, EX001_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[key] = module
    spec.loader.exec_module(module)
    return module
