"""order_030：Encoder と V を固定し，Decoder だけを学習する VP-CAE．

構造（先輩の定式化 z ≈ V a，μ なし．Decoder の追加学習は AI エディタの提案）:
    z = Encoder(x)（固定） → a = BCD(z; V)（固定の V） → x_hat = Decoder(V a)（学習する）
"""

import os
import sys

import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ft_common import d3, ev7, set_precision, v3  # noqa: E402


class DecoderFTVPCAE(nn.Module):
    """Encoder と V を固定した VP-CAE．学習するのは Decoder だけである．"""

    def __init__(self, dt=128, seed=0):
        """
        Args:
            dt (int): パターン数 D̃．
            seed (int): ex003 の AE と ex007 の V の seed．
        """
        super().__init__()
        self.ae = v3.load_trained_ae("theis", seed, "cpu")
        P = torch.load(ev7.vp_dir(dt, seed) / "patterns.pt", map_location="cpu")
        if float(P["mu"].abs().max()) != 0.0:
            raise ValueError("μ が零でない V は用いない（先輩の定式化）")
        self.register_buffer("V", P["V"].clone())
        self.register_buffer("mu", P["mu"].clone())
        self.tol = P["tol"]
        self.ae.encoder.requires_grad_(False)

    def decoder_parameters(self):
        """学習するパラメータ（Decoder）を返す．

        Returns:
            list[nn.Parameter]: Decoder のパラメータ．
        """
        return list(self.ae.decoder.parameters())

    @torch.no_grad()
    def approximate(self, x):
        """画像の特徴量を V a で近似する（勾配なし．Encoder と BCD は評価時と同じ FP32 で計算する）．

        Args:
            x (torch.Tensor): 画像 (B,3,H,W)，0〜255．H, W は 8 の倍数．
        Returns:
            tuple[torch.Tensor, torch.Tensor]: V a (B,D,H/8,W/8)，符号 a (B·h·w, D̃)．
        """
        tf32 = torch.backends.cuda.matmul.allow_tf32
        set_precision(False)
        z = self.ae.encode(x)
        A, _ = v3.bcd_encode(d3.latent_to_rows(z), {"V": self.V, "mu": self.mu, "tol": self.tol})
        zq = d3.rows_to_latent(A @ self.V.T, z.shape)
        set_precision(tf32)
        return zq, A

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): 画像 (B,3,H,W)，0〜255．
        Returns:
            tuple[torch.Tensor, torch.Tensor]: 復元画像 (B,3,H,W)（クリップ前），近似した特徴量 V a．
        """
        zq, _ = self.approximate(x)
        return self.ae.decode(zq), zq


def load_model(ModelClass=DecoderFTVPCAE, weight_path=None, seed=0, **model_kwargs):
    """モデルを作り，必要に応じて重みを読み込む．

    Args:
        ModelClass (type[nn.Module]): DecoderFTVPCAE．
        weight_path (str | Path | None): state_dict のファイル．
        seed (int): ex003 の AE と V の seed（乱数による初期化は行わない）．
        **model_kwargs: dt．
    Returns:
        nn.Module: モデル．
    """
    model = ModelClass(seed=seed, **model_kwargs)
    if weight_path is not None:
        model.load_state_dict(torch.load(weight_path, map_location="cpu"))
    return model
