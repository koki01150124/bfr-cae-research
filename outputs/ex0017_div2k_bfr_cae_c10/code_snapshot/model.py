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


# ===== order_012：BER を条件とする Decoder（C10）=====
FILM_LAYER = 2        # FiLM を適用する Decoder の添字（最初の PixelShuffle + LeakyReLU の出力，128 ch，H/4 x W/4）
FILM_CHANNELS = 128   # FILM_LAYER の出力チャネル数
FILM_HIDDEN = 64      # FiLM 係数を生成する MLP の中間次元
BER_NORM = 0.1        # p の正規化（p / BER_NORM．学習・評価の BER 範囲 0〜0.10 を 0〜1 に写す）
CONST_COND = 0.5      # cond_mode="const"（容量対照 C）の正規化後の固定入力（p = 0.05 相当）
COND_MODES = ("ber", "const")


class FiLM(nn.Module):
    """スカラー条件 p からチャネル別の scale / shift を生成し，特徴に適用する（Feature-wise Linear Modulation）．

    h' = (1 + Δγ(c)) ⊙ h + β(c)，[Δγ, β] = W2 LeakyReLU(W1 c + b1) + b2，c = p / BER_NORM．
    W2，b2 を 0 で初期化するため，学習開始時は恒等変換となる．
    """

    def __init__(self, channels=FILM_CHANNELS, hidden=FILM_HIDDEN):
        """
        Args:
            channels (int): 変調する特徴のチャネル数．
            hidden (int): MLP の中間次元．
        """
        super().__init__()
        self.channels = channels
        self.mlp = nn.Sequential(nn.Linear(1, hidden), nn.LeakyReLU(), nn.Linear(hidden, 2 * channels))
        nn.init.zeros_(self.mlp[2].weight)
        nn.init.zeros_(self.mlp[2].bias)

    def coefficients(self, c):
        """正規化済みの条件から (Δγ, β) を求める．

        Args:
            c (torch.Tensor): 正規化済みの条件．形状 (B,)．
        Returns:
            tuple[torch.Tensor, torch.Tensor]: Δγ，β．いずれも形状 (B, channels)．
        """
        out = self.mlp(c.view(-1, 1))
        return out[:, :self.channels], out[:, self.channels:]

    def forward(self, h, c):
        """特徴を変調する．

        Args:
            h (torch.Tensor): 特徴．形状 (B, channels, h, w)．
            c (torch.Tensor): 正規化済みの条件．形状 (B,)．
        Returns:
            torch.Tensor: 変調後の特徴．形状 (B, channels, h, w)．
        """
        d_gamma, beta = self.coefficients(c)
        return (1 + d_gamma)[:, :, None, None] * h + beta[:, :, None, None]


class CAEBerCond(CAE):
    """Decoder に通信路の BER を条件入力する CAE（order_012 の C10）．

    Encoder，二値化，潜在の形状，Decoder の各層は CAE と同一であり，Decoder の FILM_LAYER の出力に FiLM を挿入する．
    CAE の部分を先に生成するため，同じ seed では CAE の部分の初期値が CAE と一致する．
    cond_mode="ber"  : FiLM の入力は p / BER_NORM（B：C10-oracle）．
    cond_mode="const": FiLM の入力は p によらず CONST_COND（C：構造・パラメータ数の対照）．
    """

    def __init__(self, latent_channels=128, cond_mode="ber"):
        """
        Args:
            latent_channels (int): 潜在チャネル数 C．
            cond_mode (str): "ber" または "const"．
        """
        if cond_mode not in COND_MODES:
            raise ValueError(f"未知の cond_mode: {cond_mode}")
        super().__init__(latent_channels)
        self.cond_mode = cond_mode
        self.film = FiLM()

    def condition(self, p, batch, device):
        """BER p を FiLM の入力（正規化済み，(B,)）に変換する．

        Args:
            p (float | torch.Tensor | None): 設定 BER．スカラーまたは形状 (B,)．None は 0 とみなす．
            batch (int): バッチサイズ B．
            device (torch.device): デバイス．
        Returns:
            torch.Tensor: 形状 (B,) の正規化済み条件．
        """
        if self.cond_mode == "const":
            return torch.full((batch,), CONST_COND, device=device)
        p = torch.as_tensor(0.0 if p is None else p, dtype=torch.float32, device=device)
        if p.dim() == 0:
            p = p.expand(batch)
        if p.shape != (batch,):
            raise ValueError(f"p の形状が不正: {tuple(p.shape)}（期待値 ({batch},)）")
        return p / BER_NORM

    def decode(self, z_bits, p=0.0):
        """二値潜在と BER から画像を復元する（Clip STE 込み）．

        Args:
            z_bits (torch.Tensor): 二値潜在．形状 (B, C, H/8, W/8)．
            p (float | torch.Tensor): Decoder に与える BER（スカラーまたは (B,)）．クリーン経路は 0．
        Returns:
            torch.Tensor: 復元画像．形状 (B, 3, H, W)．
        """
        h = self.decoder[:FILM_LAYER + 1](z_bits)
        h = self.film(h, self.condition(p, z_bits.size(0), z_bits.device))
        return clip_ste(self.decoder[FILM_LAYER + 1:](h))

    def decode_with_features(self, z_bits, layer, p=0.0):
        """C10 では中間特徴の取り出しに対応しない（自己蒸留とは組み合わせない）．"""
        raise NotImplementedError("CAEBerCond は decode_with_features に対応しない")


def model_spec(cfg):
    """学習設定からモデルのクラスと引数を決める（CAE / CAEBerCond）．

    Args:
        cfg (dict): 学習設定（config.json または hp）．"model"（"cae" または "ber_cond"），"cond_mode"，"latent_channels" を参照する．
    Returns:
        tuple[type, dict]: モデルのクラスと，load_model に渡すキーワード引数．
    """
    kwargs = {"latent_channels": cfg["latent_channels"]}
    if cfg.get("model", "cae") == "ber_cond":
        return CAEBerCond, {**kwargs, "cond_mode": cfg.get("cond_mode", "ber")}
    return CAE, kwargs


def decode_with_ber(model, z_bits, p):
    """モデルの種類によらず復元する（CAEBerCond には p を渡し，CAE は p を用いない）．

    Args:
        model (CAE): モデル．
        z_bits (torch.Tensor): 二値潜在．形状 (B, C, H/8, W/8)．
        p (float | torch.Tensor): Decoder に与える BER．
    Returns:
        torch.Tensor: 復元画像．形状 (B, 3, H, W)．
    """
    if isinstance(model, CAEBerCond):
        return model.decode(z_bits, p)
    return model.decode(z_bits)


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
