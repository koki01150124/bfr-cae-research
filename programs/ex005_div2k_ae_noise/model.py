"""order_020：特徴量にノイズを加えて学習する AE（ex003 の Theis 構造を用いる）．

学習時の順伝播:
    z = e(x)，ñ ~ N(0, (ρ/D) · mean‖z‖² · I)（mean‖z‖² はミニバッチ内の位置ごとの ‖z‖² の平均．勾配は流さない），
    x̂ = d(z + ñ)．
ノイズの分散を z の大きさに比例させるため，Encoder が z を全体に拡大・縮小しても信号とノイズの比は変わらない．
検証と評価ではノイズを加えない（clean）場合と加える（noisy）場合の両方を計算できる．
"""

import os
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.append(str(Path(__file__).resolve().parents[1] / "ex0032_kodak_vpcae_structure"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".ai", "ai-dev-kit", "src"))
from ext import d3, m3  # noqa: E402
from machine_learning_utils import set_seed  # noqa: E402

LATENT_CHANNELS = 96


class NoisyAE(nn.Module):
    """特徴量にノイズを加えて学習する AE．"""

    def __init__(self, rho, latent_channels=LATENT_CHANNELS):
        """
        Args:
            rho (float): ノイズの相対的な大きさ ρ（ノイズの二乗ノルムの期待値 / 特徴量の二乗ノルムの平均）．
            latent_channels (int): 特徴量の次元 D．
        """
        super().__init__()
        self.ae = m3.TheisAE(latent_channels)
        self.rho = rho

    def add_noise(self, z):
        """特徴量にガウスノイズを加える．

        Args:
            z (torch.Tensor): 特徴量 (B,D,h,w)．
        Returns:
            torch.Tensor: z + ñ（形状は z と同じ）．
        """
        energy = d3.latent_to_rows(z).detach().pow(2).sum(dim=1).mean()
        std = torch.sqrt(self.rho * energy / z.shape[1])
        return z + torch.randn_like(z) * std

    def forward(self, x, noisy=True):
        """
        Args:
            x (torch.Tensor): 画像 (B,3,H,W)，0〜255．
            noisy (bool): ノイズを加えるか．
        Returns:
            tuple[torch.Tensor, torch.Tensor]: 復元画像 (B,3,H,W)（クリップ前），特徴量 z (B,D,h,w)．
        """
        z = self.ae.encode(x)
        return self.ae.decode(self.add_noise(z) if noisy else z), z


def load_model(ModelClass, weight_path=None, seed=0, **model_kwargs):
    """モデルをインスタンス化し，必要に応じて重みを読み込む．

    Args:
        ModelClass (type[nn.Module]): NoisyAE．
        weight_path (str | None): 重みファイル．NoisyAE の state_dict，"model" キーを持つチェックポイント，
            または TheisAE の state_dict（ex003 の AE．キーに "ae." を補う）．
        seed (int): パラメータ初期化の乱数シード．
        **model_kwargs: ModelClass への引数（rho）．
    Returns:
        nn.Module: モデル．
    """
    set_seed(seed)
    model = ModelClass(**model_kwargs)
    if weight_path is not None:
        state = torch.load(weight_path, map_location="cpu", weights_only=False)
        state = state["model"] if "model" in state else state
        if not any(k.startswith("ae.") for k in state):
            state = {f"ae.{k}": v for k, v in state.items()}
        model.load_state_dict(state)
    return model
