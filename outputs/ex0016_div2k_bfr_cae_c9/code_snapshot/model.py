"""CAE / BFR-CAE のモデル定義と，潜在ビットに対する二元対称通信路（BSC）．

計算仕様（参照実装 ../autoencoder の src/models.py，src/channels.py と同一の演算）:
    Encoder : x (B,3,H,W) -> 連続潜在 z ∈ (0,1)^(B,C,H/8,W/8)   （最終段 GroupNorm(1,C) -> Sigmoid）
    Binarize: z_hat = 1[z >= 0.5]，逆伝播は恒等（STE）
    BSC     : z_tilde = |z_hat - m|，m ~ Bernoulli(p)  （p <= 0 のときは z_hat をそのまま返す）
    Decoder : z -> x' (B,3,H,W)，出力は Clip(x', 0, 1)，逆伝播は恒等（STE）
"""

import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".ai", "ai-dev-kit", "src"))
from machine_learning_utils import set_seed  # noqa: E402

DOWNSAMPLE = 8  # Encoder の空間ダウンサンプル率（stride-2 畳み込み 3 段）


class _BinarizeSTE(torch.autograd.Function):
    """しきい値 0.5 の二値化．逆伝播は勾配をそのまま通す（STE）．"""

    @staticmethod
    def forward(ctx, x):
        return (x >= 0.5).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output


class _ClipSTE(torch.autograd.Function):
    """[0, 1] へのクランプ．逆伝播は範囲外でも勾配をそのまま通す（STE）．"""

    @staticmethod
    def forward(ctx, x):
        return x.clamp(0.0, 1.0)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output


def binarize(z):
    """連続潜在を {0,1} に二値化する（STE）．

    Args:
        z (torch.Tensor): 連続潜在．形状 (B, C, h, w)，値域 (0, 1)．
    Returns:
        torch.Tensor: 二値潜在 z_hat．形状 (B, C, h, w)，値は 0 または 1．
    """
    return _BinarizeSTE.apply(z)


def clip_ste(x):
    """復元画像を [0,1] にクランプする（STE）．

    Args:
        x (torch.Tensor): Decoder の生出力．形状 (B, 3, H, W)．
    Returns:
        torch.Tensor: クランプ後の画像．形状 (B, 3, H, W)．
    """
    return _ClipSTE.apply(x)


def sample_flip_mask(z_hat, p, generator=None):
    """BSC の反転マスク m ~ Bernoulli(p) を生成する．

    Args:
        z_hat (torch.Tensor): 二値潜在．形状 (B, C, h, w)．マスクの形状・デバイス・dtype の基準．
        p (float): ビット反転確率（BER）．0 <= p <= 1．
        generator (torch.Generator | None): 乱数生成器（z_hat と同じデバイス）．None なら大域乱数．
    Returns:
        torch.Tensor: 反転マスク．形状 (B, C, h, w)，値は 0 または 1．
    """
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"BER は [0, 1] の範囲で指定する: p={p}")
    return torch.bernoulli(torch.full_like(z_hat, p), generator=generator)


BSC_GRAD_MODES = ("abs", "xor")


def flip_bits(z_hat, mask, mode="abs"):
    """反転マスクに従ってビットを反転する．二値入力に対する順伝播は両方式で同一であり，逆伝播のみ異なる．

    mode="abs"（既定，参照実装と同じ）: z_tilde = |z_hat - m|．勾配 dz_tilde/dz_hat = sign(z_hat - m)．
    mode="xor"（代数的 XOR）         : z_tilde = z_hat (1 - m) + (1 - z_hat) m．勾配 = 1 - 2m．
    (z_hat, m) = (0,0), (0,1), (1,0), (1,1) の順に，勾配は abs で [0, -1, +1, 0]，xor で [+1, -1, +1, -1] となる．

    Args:
        z_hat (torch.Tensor): 二値潜在．形状 (B, C, h, w)．
        mask (torch.Tensor): 反転マスク．形状 (B, C, h, w)，値は 0 または 1．
        mode (str): "abs" または "xor"．
    Returns:
        torch.Tensor: 反転後の潜在 z_tilde．形状 (B, C, h, w)．
    """
    if mode == "abs":
        return torch.abs(z_hat - mask)
    if mode == "xor":
        return z_hat * (1 - mask) + (1 - z_hat) * mask
    raise ValueError(f"未知の BSC 勾配方式: {mode}")


def bsc(z_hat, p, generator=None, mode="abs"):
    """二元対称通信路（Binary Symmetric Channel，BSC）．

    参照実装と同じく p <= 0 の場合は入力テンソルをそのまま返す（勾配も恒等，乱数も消費しない）．

    Args:
        z_hat (torch.Tensor): 二値潜在．形状 (B, C, h, w)．
        p (float): ビット反転確率（BER）．
        generator (torch.Generator | None): 乱数生成器．
        mode (str): 逆伝播の方式（"abs" または "xor"，flip_bits を参照）．
    Returns:
        torch.Tensor: 反転後の潜在 z_tilde．形状 (B, C, h, w)．
    """
    if p <= 0.0:
        return z_hat
    return flip_bits(z_hat, sample_flip_mask(z_hat, p, generator), mode)


class _Residual(nn.Module):
    """残差接続 y = x + f(x)．"""

    def __init__(self, body):
        """
        Args:
            body (nn.Module): 入出力形状が等しいブロック f．
        """
        super().__init__()
        self.body = body

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): 形状 (B, C, h, w)．
        Returns:
            torch.Tensor: 形状 (B, C, h, w)．
        """
        return x + self.body(x)


def _conv_down(cin, cout):
    """反射パディング付き 5x5 stride-2 畳み込み（空間 1/2）．"""
    return [nn.ReflectionPad2d(2), nn.Conv2d(cin, cout, 5, 2, 0)]


def _enc_res(ch):
    """Encoder 用残差ブロック（反射パディング 3x3 畳み込み x2）．"""
    return _Residual(nn.Sequential(
        nn.ReflectionPad2d(1), nn.Conv2d(ch, ch, 3, 1, 0), nn.LeakyReLU(),
        nn.ReflectionPad2d(1), nn.Conv2d(ch, ch, 3, 1, 0),
    ))


def _dec_res(ch):
    """Decoder 用残差ブロック（ゼロパディング 3x3 畳み込み x2）．"""
    return _Residual(nn.Sequential(
        nn.Conv2d(ch, ch, 3, 1, 1), nn.LeakyReLU(), nn.Conv2d(ch, ch, 3, 1, 1),
    ))


def _subpix(cin, cout):
    """3x3 畳み込み -> PixelShuffle(2) -> LeakyReLU（空間 2 倍）．"""
    return [nn.Conv2d(cin, cout * 4, 3, 1, 1), nn.PixelShuffle(2), nn.LeakyReLU()]


class CAE(nn.Module):
    """二値潜在を持つ圧縮オートエンコーダ（CAE）．CAE と BFR-CAE で同一構造を用いる．"""

    def __init__(self, latent_channels=128):
        """
        Args:
            latent_channels (int): 潜在チャネル数 C．bpp = C / 64．
        """
        super().__init__()
        self.latent_channels = latent_channels
        self.encoder = nn.Sequential(
            *_conv_down(3, 64), nn.LeakyReLU(),
            *_conv_down(64, 128), nn.LeakyReLU(),
            _enc_res(128), _enc_res(128), _enc_res(128),
            *_conv_down(128, latent_channels),
            nn.GroupNorm(1, latent_channels),
            nn.Sigmoid(),
        )
        self.decoder = nn.Sequential(
            *_subpix(latent_channels, 128),
            _dec_res(128), _dec_res(128), _dec_res(128),
            *_subpix(128, 64),
            nn.Conv2d(64, 12, 3, 1, 1),
            nn.PixelShuffle(2),
        )

    def encode(self, x):
        """画像を連続潜在 z と二値潜在 z_hat に変換する．

        Args:
            x (torch.Tensor): 入力画像．形状 (B, 3, H, W)，値域 [0,1]，H, W は 8 の倍数．
        Returns:
            tuple[torch.Tensor, torch.Tensor]: z, z_hat．いずれも形状 (B, C, H/8, W/8)．
        """
        z = self.encoder(x)
        return z, binarize(z)

    def decode(self, z_bits):
        """二値潜在から画像を復元する（Clip STE 込み）．

        Args:
            z_bits (torch.Tensor): 二値潜在．形状 (B, C, H/8, W/8)．
        Returns:
            torch.Tensor: 復元画像．形状 (B, 3, H, W)，値域 [0,1]．
        """
        return clip_ste(self.decoder(z_bits))

    def decode_with_features(self, z_bits, layer):
        """二値潜在から画像を復元し，Decoder の中間特徴も返す（order_011，C9 の自己蒸留用）．

        decode と同じモジュールを同じ順に実行するため，復元画像は decode(z_bits) と一致する．
        layer は self.decoder（nn.Sequential）の添字で，その層の出力を特徴とする．
        例: layer=5 は 3 個目の残差ブロックの出力（形状 (B, 128, H/4, W/4)）．

        Args:
            z_bits (torch.Tensor): 二値潜在．形状 (B, C, H/8, W/8)．
            layer (int): 特徴を取り出す self.decoder の添字（0 <= layer < len(self.decoder)）．
        Returns:
            tuple[torch.Tensor, torch.Tensor]: 復元画像 (B, 3, H, W)，中間特徴（形状は layer に依存）．
        """
        if not 0 <= layer < len(self.decoder):
            raise ValueError(f"layer は 0 以上 {len(self.decoder)} 未満で指定する: {layer}")
        feat = self.decoder[:layer + 1](z_bits)
        return clip_ste(self.decoder[layer + 1:](feat)), feat

    def forward(self, x):
        """クリーン経路の順伝播．

        Args:
            x (torch.Tensor): 入力画像．形状 (B, 3, H, W)．
        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor]: x_hat (B,3,H,W)，z，z_hat (B,C,H/8,W/8)．
        """
        z, z_hat = self.encode(x)
        return self.decode(z_hat), z, z_hat


def bpp_from_shapes(latent_shape, image_shape):
    """二値潜在のビット数から bpp（bits per pixel）を計算する．

    Args:
        latent_shape (tuple[int, ...]): 二値潜在の形状 (B, C, h, w)．
        image_shape (tuple[int, ...]): 入力画像の形状 (B, 3, H, W)．
    Returns:
        float: bpp = C * h * w / (H * W)．
    """
    _, c, h, w = latent_shape
    return c * h * w / (image_shape[-2] * image_shape[-1])


def load_model(ModelClass, weight_path=None, seed=0, **model_kwargs):
    """モデルをインスタンス化し，必要に応じて重みを読み込む．

    Args:
        ModelClass (type[nn.Module]): モデルクラス．
        weight_path (str | None): 重みファイル．state_dict 単体またはチェックポイント辞書（"model" キー）．
        seed (int): パラメータ初期化の乱数シード．
        **model_kwargs: ModelClass へのキーワード引数（例: latent_channels）．
    Returns:
        nn.Module: モデル．
    """
    set_seed(seed)
    model = ModelClass(**model_kwargs)
    if weight_path is not None:
        state = torch.load(weight_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"] if "model" in state else state)
    return model
