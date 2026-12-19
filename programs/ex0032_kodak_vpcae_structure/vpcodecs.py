"""order_020：特徴量 z の固定長の符号化（VP-CAE の表し方の拡張と，固定長のスカラー量子化）．

全ての符号化器は同じインタフェースを持つ:
    fit(Z)            : 学習特徴量 Z (N, D) から符号化器のパラメータを学習する
    encode(rows)      : 特徴量 (N, D) → 符号 (N, B)（0 / 1 の float32）と統計（BCD の走査回数など）
    decode(bits)      : 符号 (N, B) → 特徴量の近似 (N, D)
    bits_per_position : 1 位置あたりのビット数 B（固定長．2 bpp で 128，1 bpp で 64）

符号化器（定式化は山富先輩の資料の z ≈ V a．チャネル平均 μ は用いない）:
    VPCodec         : 単段の VP．V は ex003 の v3.learn（交互最適化，λ = 0，c = 2/D̃，center=False）で学習し，
                      符号化は ex003 の v3.bcd_encode（BCD，初期値 Bernoulli(0.5)，seed 0）．D̃ = 0 なら常に零ベクトル
    MultiStageCodec : 多段の VP．z ≈ Σ_s V_s a_s．段 s は前の段までの残りを VPCodec で近似する（学習も符号化も順に行う）
    SplitCodec      : 主成分への回転 y = Uᵀ z（U は学習特徴量の共分散の固有ベクトル）の次元を組に分け，
                      組ごとに VPCodec または MultiStageCodec で近似する．組のビット数は二次モーメントに基づく貪欲法で配分する
    ScalarQuantCodec: 比べる基準．回転 y = Uᵀ z の成分ごとに，固有値に基づく貪欲法で整数ビット b_i を配分し，
                      2^{b_i} 段階の Lloyd-Max 量子化器（学習特徴量で求める）で量子化する．b_i = 0 の成分は学習特徴量の平均で置き換える
"""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ext import v3  # noqa: E402

LLOYD_ITERS = 50
CENTER_VP = False  # 先輩の定式化（μ なし）
SEED = 0


def pca_basis(Z):
    """学習特徴量の共分散の固有ベクトルと固有値（降順）を求める．

    Args:
        Z (torch.Tensor): 学習特徴量 (N, D)．
    Returns:
        tuple[torch.Tensor, torch.Tensor]: U (D, D)（列が固有ベクトル，float32），固有値 (D,)（float64）．
    """
    lam, U = torch.linalg.eigh(torch.cov(Z.double().T))
    order = torch.argsort(lam, descending=True)
    return U[:, order].float().contiguous(), lam[order].clamp_min(0)


def greedy_allocation(energy, dims, total_bits):
    """1 ビットずつ，誤差の減少の見込みが最大の組に配る（誤差のモデル E_g 4^{-b_g / d_g}）．

    Args:
        energy (list[float]): 組ごとのエネルギー E_g．
        dims (list[int]): 組ごとの次元数 d_g（スカラー量子化では全て 1）．
        total_bits (int): 配る総ビット数．
    Returns:
        list[int]: 組ごとのビット数．
    """
    bits = [0] * len(energy)
    for _ in range(total_bits):
        gain = [e * 4 ** (-b / d) * (1 - 4 ** (-1 / d)) for e, b, d in zip(energy, bits, dims)]
        bits[int(np.argmax(gain))] += 1
    return bits


class VPCodec:
    """単段の VP（z ≈ V a，μ なし）．"""

    def __init__(self, dt):
        """
        Args:
            dt (int): パターン数 D̃（1 位置あたりのビット数）．
        """
        self.dt = dt
        self.bits_per_position = dt
        self.P = None

    def fit(self, Z, desc=""):
        """V を交互最適化で学習する．

        Args:
            Z (torch.Tensor): 学習特徴量 (N, d)．
            desc (str): 進捗表示の名前．
        Returns:
            torch.Tensor: 学習特徴量の近似 (N, d)．
        """
        self.dim = Z.shape[1]
        if self.dt == 0:
            self.info = {"train_rel_err": 1.0, "iterations": 0}
            return torch.zeros_like(Z)
        self.P = v3.learn(Z, self.dt, "2/Dt", CENTER_VP, SEED, desc=desc)
        self.info = {k: self.P[k] for k in ("train_rel_err", "iterations", "stop_reason", "used_patterns", "time_sec")}
        A, _ = v3.bcd_encode(Z, self.P)
        return v3.reconstruct_rows(A, self.P)

    def encode(self, rows):
        """BCD で符号にする．

        Args:
            rows (torch.Tensor): 特徴量 (N, d)．
        Returns:
            tuple[torch.Tensor, dict]: 符号 (N, D̃)，統計（sweeps）．
        """
        if self.dt == 0:
            return torch.zeros(rows.shape[0], 0, device=rows.device), {"sweeps": 0}
        A, st = v3.bcd_encode(rows, self.P)
        return A, {"sweeps": st["sweeps"]}

    def decode(self, bits):
        """符号から近似 V a を作る．

        Args:
            bits (torch.Tensor): 符号 (N, D̃)．
        Returns:
            torch.Tensor: 近似 (N, d)．
        """
        if self.dt == 0:
            return torch.zeros(bits.shape[0], self.dim, device=bits.device)
        return v3.reconstruct_rows(bits, self.P)


class MultiStageCodec:
    """多段の VP（z ≈ Σ_s V_s a_s）．"""

    def __init__(self, stage_bits):
        """
        Args:
            stage_bits (list[int]): 段ごとのパターン数．
        """
        self.stages = [VPCodec(b) for b in stage_bits]
        self.bits_per_position = sum(stage_bits)

    def fit(self, Z, desc=""):
        """段ごとに，前の段までの残りを近似する V_s を学習する．

        Args:
            Z (torch.Tensor): 学習特徴量 (N, d)．
            desc (str): 進捗表示の名前．
        Returns:
            torch.Tensor: 学習特徴量の近似 (N, d)．
        """
        approx = torch.zeros_like(Z)
        for s, st in enumerate(self.stages):
            approx = approx + st.fit(Z - approx, desc=f"{desc} stage{s + 1}")
        self.info = {"stages": [st.info for st in self.stages]}
        return approx

    def encode(self, rows):
        """段ごとに順に，前の段までの残りを BCD で符号にする．

        Args:
            rows (torch.Tensor): 特徴量 (N, d)．
        Returns:
            tuple[torch.Tensor, dict]: 符号 (N, ΣD̃_s)，統計（sweeps：段の最大）．
        """
        approx, codes, sweeps = torch.zeros_like(rows), [], 0
        for st in self.stages:
            a, s = st.encode(rows - approx)
            approx = approx + st.decode(a)
            codes.append(a)
            sweeps = max(sweeps, s["sweeps"])
        return torch.cat(codes, dim=1), {"sweeps": sweeps}

    def decode(self, bits):
        """段ごとの近似を足し合わせる．

        Args:
            bits (torch.Tensor): 符号 (N, ΣD̃_s)．
        Returns:
            torch.Tensor: 近似 (N, d)．
        """
        out, i = None, 0
        for st in self.stages:
            part = st.decode(bits[:, i:i + st.bits_per_position])
            out = part if out is None else out + part
            i += st.bits_per_position
        return out


class SplitCodec:
    """主成分に回転し，次元を組に分けて組ごとに VP で近似する．"""

    def __init__(self, total_bits, boundaries, stages=1):
        """
        Args:
            total_bits (int): 1 位置あたりの総ビット数．
            boundaries (list[int]): 組の境界（例 [0, 8, 24, 48, 96]）．
            stages (int): 組ごとの段数（1 なら単段）．
        """
        self.total_bits, self.boundaries, self.n_stages = total_bits, boundaries, stages
        self.bits_per_position = total_bits

    def _make(self, b):
        """組のビット数 b から，組の符号化器を作る．

        Args:
            b (int): 組のビット数．
        Returns:
            VPCodec | MultiStageCodec: 符号化器．
        """
        if self.n_stages == 1 or b < self.n_stages:
            return VPCodec(b)
        base = [b // self.n_stages] * self.n_stages
        for i in range(b - sum(base)):
            base[i] += 1
        return MultiStageCodec(base)

    def fit(self, Z, desc=""):
        """回転と組のビット配分を決め，組ごとに符号化器を学習する．

        Args:
            Z (torch.Tensor): 学習特徴量 (N, D)．
            desc (str): 進捗表示の名前．
        Returns:
            torch.Tensor: 学習特徴量の近似 (N, D)．
        """
        self.U, self.eig = pca_basis(Z)
        Y = Z @ self.U
        groups = list(zip(self.boundaries[:-1], self.boundaries[1:]))
        energy = [float(Y[:, a:b].double().pow(2).sum(1).mean()) for a, b in groups]  # μ なしで近似するため二次モーメント
        self.alloc = greedy_allocation(energy, [b - a for a, b in groups], self.total_bits)
        self.codecs = [self._make(b) for b in self.alloc]
        parts = [c.fit(Y[:, a:b].contiguous(), desc=f"{desc} g{a}-{b}") for c, (a, b) in zip(self.codecs, groups)]
        self.info = {"allocation": self.alloc, "group_energy": energy, "groups": [c.info for c in self.codecs]}
        return torch.cat(parts, dim=1) @ self.U.T

    def encode(self, rows):
        """回転して組ごとに符号にする．

        Args:
            rows (torch.Tensor): 特徴量 (N, D)．
        Returns:
            tuple[torch.Tensor, dict]: 符号 (N, total_bits)，統計（sweeps：組の最大）．
        """
        Y = rows @ self.U
        codes, sweeps = [], 0
        for c, (a, b) in zip(self.codecs, zip(self.boundaries[:-1], self.boundaries[1:])):
            code, s = c.encode(Y[:, a:b].contiguous())
            codes.append(code)
            sweeps = max(sweeps, s["sweeps"])
        return torch.cat(codes, dim=1), {"sweeps": sweeps}

    def decode(self, bits):
        """組ごとに近似し，回転を戻す．

        Args:
            bits (torch.Tensor): 符号 (N, total_bits)．
        Returns:
            torch.Tensor: 近似 (N, D)．
        """
        parts, i = [], 0
        for c in self.codecs:
            parts.append(c.decode(bits[:, i:i + c.bits_per_position]))
            i += c.bits_per_position
        return torch.cat(parts, dim=1) @ self.U.T


def lloyd_max(x, levels, iters=LLOYD_ITERS):
    """1 次元の Lloyd-Max 量子化器（平均二乗誤差を最小にする代表値）を求める．

    Args:
        x (torch.Tensor): 学習データ (N,)（float64）．
        levels (int): 代表値の数．
        iters (int): 反復回数．
    Returns:
        torch.Tensor: 昇順の代表値 (levels,)．
    """
    q = torch.linspace(0, 1, levels + 2, dtype=x.dtype, device=x.device)[1:-1]
    c = torch.quantile(x, q) if x.numel() <= 16_000_000 else torch.quantile(x[::4], q)
    for _ in range(iters):
        idx = torch.bucketize(x, (c[1:] + c[:-1]) / 2)
        s = torch.zeros_like(c).index_add_(0, idx, x)
        n = torch.zeros_like(c).index_add_(0, idx, torch.ones_like(x))
        c = torch.where(n > 0, s / n.clamp_min(1), c).sort().values
    return c


class ScalarQuantCodec:
    """比べる基準：主成分への回転と，成分ごとの固定長の Lloyd-Max 量子化．"""

    def __init__(self, total_bits):
        """
        Args:
            total_bits (int): 1 位置あたりの総ビット数．
        """
        self.total_bits = total_bits
        self.bits_per_position = total_bits

    def fit(self, Z, desc=""):
        """回転，ビット配分，量子化器を学習する．

        Args:
            Z (torch.Tensor): 学習特徴量 (N, D)．
            desc (str): 進捗表示の名前（未使用）．
        Returns:
            torch.Tensor: 学習特徴量の近似 (N, D)．
        """
        self.U, self.eig = pca_basis(Z)
        Y = (Z @ self.U).double()
        self.alloc = greedy_allocation(self.eig.tolist(), [1] * Z.shape[1], self.total_bits)
        self.mean = Y.mean(0)
        self.centroids = [lloyd_max(Y[:, i], 2 ** b) if b > 0 else None for i, b in enumerate(self.alloc)]
        self.info = {"allocation": self.alloc, "eigenvalues": self.eig.tolist()}
        return self.decode(self.encode(Z)[0])

    def encode(self, rows):
        """成分ごとに量子化し，代表値の番号を b_i ビットの 2 進数で並べる．

        Args:
            rows (torch.Tensor): 特徴量 (N, D)．
        Returns:
            tuple[torch.Tensor, dict]: 符号 (N, total_bits)，統計（sweeps は 0）．
        """
        Y = (rows @ self.U).double()
        cols = []
        for i, (b, c) in enumerate(zip(self.alloc, self.centroids)):
            if b == 0:
                continue
            idx = torch.bucketize(Y[:, i], (c[1:] + c[:-1]) / 2)
            shifts = torch.arange(b - 1, -1, -1, device=rows.device)
            cols.append(((idx[:, None] >> shifts) & 1).float())
        return torch.cat(cols, dim=1), {"sweeps": 0}

    def decode(self, bits):
        """符号から代表値を求め，回転を戻す．

        Args:
            bits (torch.Tensor): 符号 (N, total_bits)．
        Returns:
            torch.Tensor: 近似 (N, D)．
        """
        Y = self.mean.repeat(bits.shape[0], 1).to(bits.device)
        j = 0
        for i, (b, c) in enumerate(zip(self.alloc, self.centroids)):
            if b == 0:
                continue
            weights = 2 ** torch.arange(b - 1, -1, -1, device=bits.device, dtype=torch.long)
            idx = (bits[:, j:j + b].long() * weights).sum(1)
            Y[:, i] = c[idx]
            j += b
        return (Y @ self.U.T.double()).float()
