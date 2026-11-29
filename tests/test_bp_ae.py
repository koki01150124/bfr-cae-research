"""order_013（BP-AE：ベクトルパターンの和による二値表現）のテスト．

- BCD の Δ の理論式が目的関数の直接計算の差と一致し，各走査と交互最適化で目的関数が増加しない．
- V 固定の小規模問題で BCD の解が局所最適（1 ビットの反転で改善しない）であり，全探索の大域最適と比較できる．
- V の更新が最小二乗解と一致し，A の要素が 0 / 1 であり，残差の逐次更新が直接計算と一致する．
- 潜在テンソルと特徴量行列の相互変換，パディングと切り戻し，AE / 二値 CAE の形状と値域．
"""

import importlib
import itertools
import sys
from pathlib import Path

import pytest
import torch

EX002 = str(Path(__file__).resolve().parents[1] / "programs" / "ex002_div2k_ae_binary_pattern")
_NAMES = ("model", "data", "train", "patterns", "evaluate", "features")


def _load_ex002():
    """ex001 と同名の ex002 のモジュールを読み込み，sys.modules と sys.path を元に戻す（ex001 のテストへの影響を避ける）．"""
    saved_modules = {k: sys.modules.pop(k) for k in _NAMES if k in sys.modules}
    saved_path = list(sys.path)
    sys.path.insert(0, EX002)
    try:
        return {n: importlib.import_module(n) for n in ("model", "data", "patterns")}
    finally:
        for k in _NAMES:
            sys.modules.pop(k, None)
        sys.modules.update(saved_modules)
        sys.path[:] = saved_path


_M = _load_ex002()
mdl, dat, pat = _M["model"], _M["data"], _M["patterns"]


def _problem(n=64, d=6, k=5, seed=0, dtype=torch.float64):
    """小規模な人工データ（Z，V，A）を作る．"""
    g = torch.Generator().manual_seed(seed)
    Z = torch.randn(n, d, generator=g, dtype=dtype)
    V = torch.randn(d, k, generator=g, dtype=dtype) * 0.7
    A = torch.bernoulli(torch.full((n, k), 0.5, dtype=dtype), generator=g)
    return Z, V, A


def _f(z, V, a, lam):
    """1 本の特徴量の目的関数 ‖z − Va‖² + λ‖a‖₁．"""
    return (z - V @ a).pow(2).sum().item() + lam * a.sum().item()


@pytest.mark.parametrize("lam", [0.0, 0.3])
def test_delta_matches_direct_objective(lam):
    Z, V, A = _problem()
    for n in range(8):
        z, a = Z[n], A[n].clone()
        r = z - V @ a
        for i in range(V.shape[1]):
            vn, g = V[:, i].pow(2).sum().item(), (r @ V[:, i]).item()
            delta = vn - 2 * g + lam if a[i] == 0 else vn + 2 * g - lam
            b = a.clone()
            b[i] = 1 - b[i]
            assert delta == pytest.approx(_f(z, V, b, lam) - _f(z, V, a, lam), abs=1e-10)


def test_residual_incremental_matches_direct():
    Z, V, A = _problem()
    r = Z - A @ V.T
    pat.bcd_sweep(V, A, r, V.pow(2).sum(dim=0), 0.1)
    assert torch.allclose(r, Z - A @ V.T, atol=1e-10)


@pytest.mark.parametrize("lam", [0.0, 0.5])
def test_bcd_sweeps_do_not_increase_objective(lam):
    Z, V, A = _problem(n=128)
    prev = pat.objective(Z, V, A, lam)["objective"]
    for _ in range(6):
        A, _ = pat.bcd(Z, V, A, lam, max_sweeps=1)
        cur = pat.objective(Z, V, A, lam)["objective"]
        assert cur <= prev + 1e-9
        prev = cur
    assert set(A.unique().tolist()) <= {0.0, 1.0}


def test_bcd_reaches_local_optimum_and_compares_with_exhaustive():
    Z, V, A = _problem(n=32, d=5, k=6)
    lam = 0.2
    A, st = pat.bcd(Z, V, A, lam, max_sweeps=100)
    assert st["converged"]
    candidates = torch.tensor(list(itertools.product([0.0, 1.0], repeat=V.shape[1])), dtype=Z.dtype)
    hits = 0
    for n in range(Z.shape[0]):
        f_bcd = _f(Z[n], V, A[n], lam)
        for i in range(V.shape[1]):  # 1 ビットの反転で改善しない（局所最適）
            b = A[n].clone()
            b[i] = 1 - b[i]
            assert _f(Z[n], V, b, lam) >= f_bcd - 1e-10
        f_all = ((Z[n] - candidates @ V.T).pow(2).sum(dim=1) + lam * candidates.sum(dim=1)).min().item()
        assert f_bcd >= f_all - 1e-10  # 大域最適以上（一致は必須としない）
        hits += abs(f_bcd - f_all) < 1e-9
    assert hits > 0


def test_update_V_is_least_squares():
    Z, _, A = _problem(n=200, d=6, k=5)
    V = pat.update_V(Z, A)
    ref = torch.linalg.lstsq(A, Z).solution.T  # min_X ‖A X − Z‖ の解 X = Vᵀ
    assert torch.allclose(V, ref, atol=1e-8)
    perturbed = V + 1e-3 * torch.randn_like(V)
    assert pat.objective(Z, V, A, 0.0)["recon_sq"] <= pat.objective(Z, perturbed, A, 0.0)["recon_sq"]


def test_update_V_unused_pattern_is_zero():
    Z, _, A = _problem(n=100, k=5)
    A[:, 2] = 0
    V = pat.update_V(Z, A)
    assert torch.allclose(V[:, 2], torch.zeros_like(V[:, 2]))
    assert torch.isfinite(V).all()


def test_alternating_optimization_is_monotone():
    Z, _, _ = _problem(n=300, d=8, k=10, dtype=torch.float32)
    lam = 0.05 * Z.pow(2).sum(dim=1).mean().item()
    V, A, hist = pat.learn_patterns(Z, 10, lam, tol=1e-6, seed=0, max_iters=20)
    objs = [hist["init"]["objective"]] + [o for it in hist["iters"] for o in (it["objective_after_A"], it["objective"])]
    assert all(b <= a * (1 + 1e-5) + 1e-6 for a, b in zip(objs, objs[1:]))
    assert set(A.unique().tolist()) <= {0.0, 1.0}
    assert V.shape == (8, 10)


def test_encode_zero_init_and_sparsity_increases_with_lambda():
    Z, _, _ = _problem(n=400, d=8, k=10, dtype=torch.float32)
    s = Z.pow(2).sum(dim=1).mean().item()
    V, _, _ = pat.learn_patterns(Z, 10, 0.0, tol=1e-6 * s, seed=0, max_iters=10)
    ratios = [pat.encode(Z, V, lp * s, 1e-6 * s)[0].mean().item() for lp in (0.0, 0.1, 1.0)]
    assert ratios[0] >= ratios[1] >= ratios[2]


def test_latent_rows_roundtrip():
    z = torch.randn(2, 4, 3, 5)
    rows = dat.latent_to_rows(z)
    assert rows.shape == (2 * 3 * 5, 4)
    assert torch.equal(rows[1 * 15 + 2 * 5 + 4], z[1, :, 2, 4])  # 行 (b, y, x) が z[b, :, y, x]
    assert torch.equal(dat.rows_to_latent(rows, z.shape), z)


def test_pad_and_crop():
    x = torch.rand(1, 3, 21, 30)
    xp, size = dat.pad_to_multiple(x, 8)
    assert xp.shape[-2:] == (24, 32) and size == (21, 30)
    assert torch.equal(dat.crop_to(xp, size), x)
    y = torch.rand(1, 3, 16, 24)
    assert dat.pad_to_multiple(y, 8)[0] is y


@pytest.mark.parametrize("mode", ["real", "binary"])
def test_model_shapes_and_ranges(mode):
    model = mdl.load_model(mdl.SimpleAE, seed=0, mode=mode)
    x = torch.rand(2, 3, 128, 128)
    x_hat, z = model(x)
    assert z.shape == (2, 128, 16, 16) and x_hat.shape == x.shape
    assert x_hat.min() >= 0 and x_hat.max() <= 1
    if mode == "binary":
        assert set(z.unique().tolist()) <= {0.0, 1.0}
    else:
        assert (z < 0).any()  # 恒等写像の出力は負の値も取る
    assert mdl.count_parameters(model) == 331_075


def test_binary_ste_passes_gradient_and_same_init():
    ae = mdl.load_model(mdl.SimpleAE, seed=0, mode="real")
    cae = mdl.load_model(mdl.SimpleAE, seed=0, mode="binary")
    for (k, a), (_, b) in zip(ae.state_dict().items(), cae.state_dict().items()):
        assert torch.equal(a, b), k  # 同じ seed では AE と CAE の初期値が一致する
    x = torch.rand(1, 3, 64, 64)
    cae(x)[0].mean().backward()
    assert cae.encoder[0].weight.grad.abs().sum() > 0


def test_bp_decode_shape_on_padded_image():
    model = mdl.load_model(mdl.SimpleAE, seed=0, mode="real")
    x = torch.rand(1, 3, 37, 50)
    xp, size = dat.pad_to_multiple(x)
    z = model.encode(xp)
    rows = dat.latent_to_rows(z)
    V = torch.randn(128, 16)
    A, _ = pat.encode(rows, V, 0.0, 1e-6, max_sweeps=3)
    x_hat = dat.crop_to(model.decode(dat.rows_to_latent(A @ V.T, z.shape)), size)
    assert x_hat.shape == x.shape
