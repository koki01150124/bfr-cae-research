"""order_019：BCD を順伝播に含む VP-CAE（End-to-End 学習用）の定義．

定式化（山富先輩の資料）: 特徴量 z ∈ ℝ^D を z ≈ V a で近似する（チャネル平均 μ は用いない）．
    V ∈ ℝ^{D×D̃} はパターン，a ∈ {0,1}^{D̃} は符号．
順伝播（ゼミで決めた方式 (B)）:
    z = e(x) → a = BCD(z; V)（勾配なし）→ ẑ = V a + (z − sg(z)) → x̂ = d(ẑ)
    ẑ の値は V a に等しい．ẑ への勾配は，V には a を通して，z にはそのまま（STE）流れる．
BCD は ex002 の patterns.encode（ex003 の推論と同じ：初期値 Bernoulli(0.5)，乱数は INFER_SEED に固定，λ = 0）を用い，
許容誤差 tol は TOL_REL × (ミニバッチの ‖z‖² の平均) とする（ex003 では学習特徴量の ‖z − μ‖² の平均を用いた）．
BCD は FP32（TF32 無効）で計算する．Encoder と Decoder は ex003 の Theis 構造（D = 96，Glorot uniform で初期化）．
"""

import os
import sys
import time

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".ai", "ai-dev-kit", "src"))
from ext import d3, m3, pt, set_precision, v3  # noqa: E402
from machine_learning_utils import set_seed  # noqa: E402

LATENT_CHANNELS = 96
NUM_PATTERNS = 128
V_SCALE_NUMERATOR = 2.0  # V の初期値の倍率 c = 2 / D̃（ex003 と同じ）


class VPCAE(nn.Module):
    """BCD を順伝播に含む VP-CAE．"""

    def __init__(self, latent_channels=LATENT_CHANNELS, num_patterns=NUM_PATTERNS, max_sweeps=pt.MAX_SWEEPS):
        """
        Args:
            latent_channels (int): 特徴量の次元 D．
            num_patterns (int): パターン数 D̃．
            max_sweeps (int): BCD の最大走査回数．
        """
        super().__init__()
        self.ae = m3.TheisAE(latent_channels)
        self.V = nn.Parameter(torch.zeros(latent_channels, num_patterns))
        self.register_buffer("v_initialized", torch.tensor(False))
        self.max_sweeps = max_sweeps

    @torch.no_grad()
    def init_patterns(self, x, seed=0):
        """V を，入力画像の特徴量からランダムに選んだ D̃ 本の 2/D̃ 倍で初期化する（ex003 の V の初期化と同じ作り方）．

        Args:
            x (torch.Tensor): 画像 (B,3,H,W)，0〜255．
            seed (int): 特徴量を選ぶ乱数シード．
        Returns:
            None
        """
        rows = d3.latent_to_rows(self.ae.encode(x))
        k = self.V.shape[1]
        V, _, _ = pt.init_patterns(rows, k, seed, "zero", V_SCALE_NUMERATOR / k)
        self.V.copy_(V)
        self.v_initialized.fill_(True)

    @torch.no_grad()
    def encode_bits(self, rows):
        """特徴量を BCD で符号にする（勾配なし，FP32）．

        Args:
            rows (torch.Tensor): 特徴量 (N, D)．
        Returns:
            tuple[torch.Tensor, dict]: 符号 a (N, D̃)（0 / 1 の float32），BCD の統計（sweeps，time（秒）など）．
        """
        tf32 = torch.backends.cuda.matmul.allow_tf32
        set_precision(False)
        v3.sync()
        t0 = time.perf_counter()
        rows = rows.detach().float()
        tol = pt.TOL_REL * rows.double().pow(2).sum(dim=1).mean().item()
        A, st = pt.encode(rows, self.V.detach().float(), 0.0, tol, "bernoulli", v3.INFER_SEED, self.max_sweeps)
        v3.sync()
        st["time"] = time.perf_counter() - t0
        set_precision(tf32)
        return A, st

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): 画像 (B,3,H,W)，0〜255．H, W は 8 の倍数．
        Returns:
            dict: x_hat（復元画像 (B,3,H,W)，クリップ前），z（特徴量 (B,D,h,w)），
                z_q（近似 V a を潜在の形にしたもの，V への勾配を持つ），A（符号 (B·h·w, D̃)），bcd（BCD の統計）．
        """
        z = self.ae.encode(x)
        rows = d3.latent_to_rows(z)
        A, st = self.encode_bits(rows)
        zq_rows = A @ self.V.T                       # V a（V への勾配を持つ）
        z_hat_rows = zq_rows + (rows - rows.detach())  # 値は V a，z への勾配はそのまま（STE）
        x_hat = self.ae.decode(d3.rows_to_latent(z_hat_rows, z.shape))
        return {"x_hat": x_hat, "z": z, "z_q": d3.rows_to_latent(zq_rows, z.shape), "A": A, "bcd": st}

    def as_vpcae_params(self, s):
        """ex003 の評価関数（v3.bcd_encode，L.evaluate_kodak）に渡す形式に変換する．

        Args:
            s (float): BCD の許容誤差の基準（特徴量の ‖z‖² の平均）．
        Returns:
            dict: V (D, D̃)，mu（零ベクトル），tol．
        """
        V = self.V.detach().float()
        return {"V": V, "mu": torch.zeros(V.shape[0], device=V.device), "tol": pt.TOL_REL * s}


def load_model(ModelClass, weight_path=None, seed=0, **model_kwargs):
    """モデルをインスタンス化し，必要に応じて重みを読み込む．

    Args:
        ModelClass (type[nn.Module]): VPCAE．
        weight_path (str | None): 重みファイル（state_dict 単体，または "model" キーを持つチェックポイント）．
        seed (int): パラメータ初期化の乱数シード．
        **model_kwargs: ModelClass への引数．
    Returns:
        nn.Module: モデル．
    """
    set_seed(seed)
    model = ModelClass(**model_kwargs)
    if weight_path is not None:
        state = torch.load(weight_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"] if "model" in state else state)
    return model
