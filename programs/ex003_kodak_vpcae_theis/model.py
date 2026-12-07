"""order_016：VP-CAE の AE（Theis 構造と 3 層構造）の定義．

2 種類の構造は，入力と出力をどちらも画素値 0〜255 のテンソル (B,3,H,W) とする共通のインタフェースを持つ．
    Theis 構造 : 正規化 → 再現実装の Encoder（ミラーパディング，64×5×5/2，128×5×5/2，Residual Block×3，D×5×5/2）
                 → z (B,D,H/8,W/8) → 再現実装の Decoder（subpix 512，Residual Block×3，subpix 256，subpix 12）→ 逆正規化
                 Encoder / Decoder は theis-cae の model.py のクラスをそのまま用いる（重みの初期化は Glorot uniform）．
                 正規化の平均と標準偏差は再現実装の stats.json（DIV2K Train の RGB 各チャネル）を用いる．
    3 層構造   : 画素値 / 255 → ex002 の Encoder（Conv 32，64，D，4×4/2，ReLU）→ z → ex002 の Decoder
                 （ConvT 64，32，3，4×4/2，ReLU，Sigmoid）→ × 255．重みの初期化は PyTorch の既定値．
量子化は含まない．出力はクリップしない（学習ではクリップ前の出力で MSE を計算し，評価時だけ 0〜255 にクリップする）．
"""

import json
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".ai", "ai-dev-kit", "src"))
from common import THEIS_ROOT, ex002, theis  # noqa: E402
from machine_learning_utils import set_seed  # noqa: E402

LATENT_CHANNELS = 96
ARCHS = ("theis", "3layer")
STATS_PATH = THEIS_ROOT / "datasets" / "ex001_kodak_cae" / "div2k_max1536" / "stats.json"


class TheisAE(nn.Module):
    """Theis 構造の AE（量子化なし）．"""

    def __init__(self, latent_channels=LATENT_CHANNELS):
        """
        Args:
            latent_channels (int): 潜在の次元 D．
        """
        super().__init__()
        tm = theis("model")
        stats = json.load(open(STATS_PATH))
        self.latent_channels = latent_channels
        self.encoder = tm.Encoder(latent_channels)
        self.decoder = tm.Decoder(latent_channels)
        self.register_buffer("pixel_mean", torch.tensor(stats["mean"], dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("pixel_std", torch.tensor(stats["std"], dtype=torch.float32).view(1, 3, 1, 1))

    def encode(self, x):
        """画像を潜在に変換する．

        Args:
            x (torch.Tensor): 形状 (B,3,H,W)，値域 0〜255．H, W は 8 の倍数．
        Returns:
            torch.Tensor: 潜在 z．形状 (B,D,H/8,W/8)．
        """
        return self.encoder((x - self.pixel_mean) / self.pixel_std)

    def decode(self, z):
        """潜在から画像を復元する（クリップしない）．

        Args:
            z (torch.Tensor): 形状 (B,D,h,w)．
        Returns:
            torch.Tensor: 形状 (B,3,8h,8w)，画素値 0〜255 のスケール．
        """
        return self.decoder(z) * self.pixel_std + self.pixel_mean

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): 形状 (B,3,H,W)，値域 0〜255．
        Returns:
            tuple[torch.Tensor, torch.Tensor]: 復元画像 (B,3,H,W)（クリップ前），潜在 (B,D,H/8,W/8)．
        """
        z = self.encode(x)
        return self.decode(z), z


class ThreeLayerAE(nn.Module):
    """3 層構造の AE（ex002 の通常 AE と同じ層構成）．"""

    def __init__(self, latent_channels=LATENT_CHANNELS):
        """
        Args:
            latent_channels (int): 潜在の次元 D．
        """
        super().__init__()
        em = ex002("model")
        self.latent_channels = latent_channels
        self.encoder = em.encoder_layers(latent_channels)
        self.decoder = em.decoder_layers(latent_channels)

    def encode(self, x):
        """画像を潜在に変換する．

        Args:
            x (torch.Tensor): 形状 (B,3,H,W)，値域 0〜255．H, W は 8 の倍数．
        Returns:
            torch.Tensor: 潜在 z．形状 (B,D,H/8,W/8)．
        """
        return self.encoder(x / 255.0)

    def decode(self, z):
        """潜在から画像を復元する．

        Args:
            z (torch.Tensor): 形状 (B,D,h,w)．
        Returns:
            torch.Tensor: 形状 (B,3,8h,8w)，値域 0〜255（Sigmoid × 255）．
        """
        return self.decoder(z) * 255.0

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): 形状 (B,3,H,W)，値域 0〜255．
        Returns:
            tuple[torch.Tensor, torch.Tensor]: 復元画像 (B,3,H,W)，潜在 (B,D,H/8,W/8)．
        """
        z = self.encode(x)
        return self.decode(z), z


MODEL_CLASSES = {"theis": TheisAE, "3layer": ThreeLayerAE}


def load_model(ModelClass, weight_path=None, seed=0, **model_kwargs):
    """モデルをインスタンス化し，必要に応じて重みを読み込む．

    Args:
        ModelClass (type[nn.Module]): TheisAE または ThreeLayerAE．
        weight_path (str | None): 重みファイル（state_dict 単体，または "model" キーを持つチェックポイント）．
        seed (int): パラメータ初期化の乱数シード．
        **model_kwargs: ModelClass への引数（latent_channels）．
    Returns:
        nn.Module: モデル．
    """
    set_seed(seed)
    model = ModelClass(**model_kwargs)
    if weight_path is not None:
        state = torch.load(weight_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"] if "model" in state else state)
    return model


def load_cae_as_ae(weight_path):
    """再現 CAE の重みから Encoder / Decoder を TheisAE に読み込む（予備実験用）．

    CAE の GSM，スケール，マスクは用いない（スケールは基本設定 λ = 1，すなわち log_scales = 0）．

    Args:
        weight_path (str | Path): 再現 CAE の final_model.pth．
    Returns:
        TheisAE: 重みを読み込んだモデル．正規化の統計量も CAE のものを用いる．
    """
    state = torch.load(weight_path, map_location="cpu", weights_only=False)
    state = state.get("model", state)
    if "log_scales" in state and float(state["log_scales"].abs().max()) != 0.0:
        raise ValueError("λ = 1 でない CAE の重みは想定していない")
    ae = TheisAE(int(state["encoder.conv3.weight"].shape[0]))
    keep = {k: v for k, v in state.items() if k.startswith(("encoder.", "decoder.", "pixel_"))}
    ae.load_state_dict(keep, strict=True)
    return ae


def round_image(x_hat):
    """復元画像を 0〜255 にクリップして整数に丸める（評価用）．

    Args:
        x_hat (torch.Tensor): 形状 (3,H,W) または (1,3,H,W)，画素値 0〜255 のスケール．
    Returns:
        numpy.ndarray: 形状 (H,W,3) の uint8 画像．
    """
    x = x_hat[0] if x_hat.dim() == 4 else x_hat
    return x.permute(1, 2, 0).round().clamp(0, 255).byte().cpu().numpy()
