"""order_022：Theis 構造の二値 CAE の定義．

構造（ex003 の TheisAE に二値化を加えたもの．二値化は ex001 の二値 CAE と同じ方法）:
    正規化 → 再現実装の Encoder（ミラーパディング，64×5×5/2，128×5×5/2，Residual Block×3，C×5×5/2）
    → GroupNorm(1, C) → Sigmoid → 二値化（0.5 以上を 1．逆伝播は恒等（STE））→ b ∈ {0,1}^(C,H/8,W/8)
    → 再現実装の Decoder（入力 C チャネル．subpix 512，Residual Block×3，subpix 256，subpix 12）→ 逆正規化
ビットレートは 1 位置（8×8 画素）あたり C ビット，すなわち C / 64 bpp．
C による違いは Encoder の最後の畳み込みと Decoder の最初の層のチャネル数だけである．
出力はクリップしない（学習ではクリップ前の出力で MSE を計算し，評価時だけ 0〜255 にクリップする）．
"""

import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ext import m1, m3  # noqa: E402

LATENT_CHANNELS = [128, 64, 32, 16]  # 2，1，0.5，0.25 bpp（学習の順番）


class TheisBinaryCAE(nn.Module):
    """Theis 構造の二値 CAE．"""

    def __init__(self, latent_channels=128):
        """
        Args:
            latent_channels (int): 潜在のチャネル数 C（1 位置あたりのビット数）．
        """
        super().__init__()
        self.latent_channels = latent_channels
        self.ae = m3.TheisAE(latent_channels)  # 正規化，Encoder，Decoder（Glorot uniform で初期化）
        self.norm = nn.GroupNorm(1, latent_channels)
        self.act = nn.Sigmoid()

    def encode_soft(self, x):
        """画像を二値化前の連続潜在にする．

        Args:
            x (torch.Tensor): 形状 (B,3,H,W)，値域 0〜255．H, W は 8 の倍数．
        Returns:
            torch.Tensor: 連続潜在．形状 (B,C,H/8,W/8)，値域 (0,1)．
        """
        return self.act(self.norm(self.ae.encode(x)))

    def encode(self, x):
        """画像をビット（二値の潜在）にする．

        Args:
            x (torch.Tensor): 形状 (B,3,H,W)，値域 0〜255．
        Returns:
            torch.Tensor: 二値の潜在．形状 (B,C,H/8,W/8)，値は 0 または 1（float）．
        """
        return m1.binarize(self.encode_soft(x))

    def decode(self, b):
        """ビットから画像を復元する（クリップしない）．

        Args:
            b (torch.Tensor): 二値の潜在．形状 (B,C,h,w)．
        Returns:
            torch.Tensor: 形状 (B,3,8h,8w)，画素値 0〜255 のスケール．
        """
        return self.ae.decode(b)

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): 形状 (B,3,H,W)，値域 0〜255．
        Returns:
            tuple[torch.Tensor, torch.Tensor]: 復元画像 (B,3,H,W)（クリップ前），二値の潜在 (B,C,H/8,W/8)．
        """
        b = self.encode(x)
        return self.decode(b), b


def load_model(ModelClass=TheisBinaryCAE, weight_path=None, seed=0, **model_kwargs):
    """モデルをインスタンス化し，必要に応じて重みを読み込む（ex003 の load_model と同じ処理）．

    Args:
        ModelClass (type[nn.Module]): TheisBinaryCAE．
        weight_path (str | Path | None): 重みファイル（state_dict 単体，または "model" キーを持つチェックポイント）．
        seed (int): パラメータ初期化の乱数シード．
        **model_kwargs: ModelClass への引数（latent_channels）．
    Returns:
        nn.Module: モデル．
    """
    return m3.load_model(ModelClass, weight_path, seed, **model_kwargs)


def pack_bits(b):
    """二値の潜在をバイト列にする（符号のファイルへの書き出し用）．

    Args:
        b (torch.Tensor): 形状 (1,C,h,w) の 0/1．
    Returns:
        bytes: C×h×w ビットを詰めたバイト列．
    """
    import numpy as np
    return np.packbits(b.detach().to(torch.uint8).cpu().numpy().reshape(-1)).tobytes()


def unpack_bits(data, shape):
    """バイト列を二値の潜在に戻す．

    Args:
        data (bytes): pack_bits の出力．
        shape (tuple[int, int, int]): (C,h,w)．
    Returns:
        torch.Tensor: 形状 (1,C,h,w) の float32 の 0/1．
    """
    import numpy as np
    n = shape[0] * shape[1] * shape[2]
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8))[:n]
    return torch.from_numpy(bits.astype("float32")).view(1, *shape)
