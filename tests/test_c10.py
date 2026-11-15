"""order_012（C10：BER を条件とする Decoder，oracle）のテスト．

- FiLM は恒等変換で初期化され，学習開始時の C10 の復元は同じ CAE の部分を持つ CAE と一致する．
- 同じ seed では CAE と CAEBerCond の CAE の部分の初期値が一致する（A と B / C の初期値の対応）．
- p の正規化と境界（0，0.10），(B,) のテンソル入力，形状の検査，定数入力の対照（cond_mode="const"）．
- 複数 BER の学習分布（離散一様，p = 0 を含む，seed で再現），複数 BER の検証の平均．
- A（multi_xor）の 1 ミニバッチは同じ BER の B0 と一致し，評価の条件入力を変えても受信ビット列は変わらない．
"""

import copy

import numpy as np
import pytest
import torch

import evaluate as ev
import train as tr
from model import BER_NORM, CAE, CAEBerCond, FILM_CHANNELS, FiLM, decode_with_ber, load_model, model_spec

N_PARAMS_CAE = 3_283_212
N_PARAMS_FILM = (1 * 64 + 64) + (64 * 2 * FILM_CHANNELS + 2 * FILM_CHANNELS)


def _pair(seed=0, lc=8):
    """同じ seed の CAE と CAEBerCond を作る．"""
    return load_model(CAE, seed=seed, latent_channels=lc), load_model(CAEBerCond, seed=seed, latent_channels=lc)


def _perturb_film(model, scale=0.5):
    """FiLM の最終層を非零にして，p によって出力が変わる状態にする．"""
    with torch.no_grad():
        model.film.mlp[2].weight.normal_(0, scale, generator=torch.Generator().manual_seed(3))
        model.film.mlp[2].bias.normal_(0, scale, generator=torch.Generator().manual_seed(4))


def test_parameter_counts_and_film_shape():
    """追加パラメータは FiLM の MLP のみ（16,768 個）であり，FiLM は (B,128,h,w) の特徴を同じ形状で返す．"""
    assert N_PARAMS_FILM == 16_768
    n_cae = sum(p.numel() for p in CAE(128).parameters())
    n_c10 = sum(p.numel() for p in CAEBerCond(128).parameters())
    assert n_cae == N_PARAMS_CAE and n_c10 - n_cae == N_PARAMS_FILM
    assert sum(p.numel() for p in CAEBerCond(128, "const").parameters()) == n_c10
    h = torch.randn(2, FILM_CHANNELS, 5, 7)
    assert FiLM()(h, torch.tensor([0.0, 1.0])).shape == h.shape


def test_same_seed_same_cae_initialization():
    """同じ seed では，CAEBerCond の Encoder / Decoder の初期値は CAE と一致する．"""
    cae, c10 = _pair(seed=5)
    c10_state = c10.state_dict()
    for k, v in cae.state_dict().items():
        assert torch.equal(v, c10_state[k]), k


def test_identity_initialization_matches_cae():
    """FiLM は恒等変換で初期化され，どの p でも C10 の復元は CAE と一致する．"""
    cae, c10 = _pair()
    cae.eval(), c10.eval()
    z = (torch.rand(3, 8, 4, 4, generator=torch.Generator().manual_seed(0)) > 0.5).float()
    for p in (0.0, 0.03, 0.1, torch.tensor([0.0, 0.05, 0.1])):
        assert torch.allclose(c10.decode(z, p), cae.decode(z), atol=1e-6)
    x = torch.rand(2, 3, 32, 32)
    assert torch.allclose(c10(x)[0], cae(x)[0], atol=1e-6)


def test_condition_normalization_and_boundaries():
    """p は p / 0.1 に正規化され，0 と 0.10 は 0 と 1 になる．(B,) の入力に対応し，形状が合わなければ例外とする．"""
    m = CAEBerCond(8)
    assert torch.allclose(m.condition(0.0, 2, "cpu"), torch.zeros(2))
    assert torch.allclose(m.condition(0.1, 2, "cpu"), torch.ones(2))
    assert torch.allclose(m.condition(None, 1, "cpu"), torch.zeros(1))
    assert torch.allclose(m.condition(torch.tensor([0.02, 0.07]), 2, "cpu"), torch.tensor([0.2, 0.7]))
    with pytest.raises(ValueError):
        m.condition(torch.tensor([0.01, 0.02, 0.03]), 2, "cpu")
    with pytest.raises(ValueError):
        CAEBerCond(8, "unknown")
    assert BER_NORM == 0.1


def test_film_uses_p_and_const_mode_ignores_p():
    """FiLM が非零なら p によって復元が変わり，cond_mode="const" では p によらず同じ復元となる．"""
    z = (torch.rand(2, 8, 4, 4, generator=torch.Generator().manual_seed(1)) > 0.5).float()
    ber_model, const_model = load_model(CAEBerCond, latent_channels=8), load_model(CAEBerCond, latent_channels=8,
                                                                                  cond_mode="const")
    for m in (ber_model, const_model):
        _perturb_film(m)
        m.eval()
    assert not torch.allclose(ber_model.decode(z, 0.0), ber_model.decode(z, 0.1))
    assert torch.equal(const_model.decode(z, 0.0), const_model.decode(z, 0.1))
    # 画像ごとの p はスカラー p をそれぞれに与えた場合と一致する
    per = ber_model.decode(z, torch.tensor([0.0, 0.1]))
    assert torch.allclose(per[0], ber_model.decode(z[:1], 0.0)[0], atol=1e-6)
    assert torch.allclose(per[1], ber_model.decode(z[1:], 0.1)[0], atol=1e-6)


def test_model_spec_and_decode_with_ber():
    """学習設定からモデルのクラスを選び，CAE では p を用いない．"""
    assert model_spec({"latent_channels": 8}) == (CAE, {"latent_channels": 8})
    hp = {**tr.METHODS["bfr_cae_c10_const"], "latent_channels": 8}
    assert model_spec(hp) == (CAEBerCond, {"latent_channels": 8, "cond_mode": "const"})
    cae = CAE(8).eval()
    z = torch.ones(1, 8, 2, 2)
    assert torch.equal(decode_with_ber(cae, z, 0.1), cae.decode(z))


def test_discrete_ber_sampling():
    """学習 BER は {0, 0.01, ..., 0.10} から一様に抽出され（p = 0 を含む），seed が同じなら同じ系列となる．"""
    hp = {**tr.METHODS["bfr_cae_c10"], **tr.PRESETS["order012_screening"]["common"], "train_ber_max": 0.1}
    assert hp["train_ber_values"] == [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1]
    rng_a, rng_b = np.random.default_rng(0), np.random.default_rng(0)
    seq_a = [tr._batch_ber(hp, True, rng_a) for _ in range(5000)]
    seq_b = [tr._batch_ber(hp, True, rng_b) for _ in range(5000)]
    assert seq_a == seq_b
    counts = {v: seq_a.count(v) for v in hp["train_ber_values"]}
    assert set(seq_a) == set(hp["train_ber_values"])
    assert all(abs(c / 5000 - 1 / 11) < 0.02 for c in counts.values())
    assert tr._batch_ber(hp, False, None) == 0.1  # 検証は validate が BER ごとに上書きする


def test_multi_ber_b0_matches_single_ber_b0_step():
    """A（multi_xor）の 1 ミニバッチは，同じ BER の B0（fixed_xor）と損失・勾配・マスクが一致する．"""
    results, grads = [], []
    for method in ("bfr_cae_fixed_xor", "bfr_cae_multi_xor"):
        hp = tr.METHODS[method]
        cls, kw = model_spec({**hp, "latent_channels": 8})
        model = load_model(cls, seed=0, **kw)
        x = torch.rand(2, 3, 32, 32, generator=torch.Generator().manual_seed(0))
        opt = torch.optim.SGD(model.parameters(), lr=0.0)
        gen = torch.Generator().manual_seed(1)
        results.append(tr.iteration(model, x, x, opt, hp["objective"], 0.07, 1e9, gen, hp["bsc_grad"]))
        grads.append(torch.cat([p.grad.flatten() for p in model.parameters()]))
    assert results[0]["loss"] == results[1]["loss"] and torch.equal(grads[0], grads[1])


def test_c10_initial_step_matches_a_on_shared_parameters():
    """恒等初期化のため，学習開始時の C10 の損失と CAE の部分の勾配は A と一致し，FiLM の最終層には勾配が流れる．"""
    out = {}
    for method in ("bfr_cae_multi_xor", "bfr_cae_c10"):
        cls, kw = model_spec({**tr.METHODS[method], "latent_channels": 8})
        model = load_model(cls, seed=0, **kw)
        x = torch.rand(2, 3, 32, 32, generator=torch.Generator().manual_seed(0))
        opt = torch.optim.SGD(model.parameters(), lr=0.0)
        res = tr.iteration(model, x, x, opt, "average", 0.05, 1e9, torch.Generator().manual_seed(1), "xor")
        out[method] = (res, model)
    (ra, ma), (rb, mb) = out["bfr_cae_multi_xor"], out["bfr_cae_c10"]
    assert ra["loss"] == pytest.approx(rb["loss"], rel=1e-6)
    for (na, pa), (nb, pb) in zip(ma.named_parameters(), [kv for kv in mb.named_parameters() if not kv[0].startswith("film")]):
        assert na == nb and torch.allclose(pa.grad, pb.grad, atol=1e-7), na
    assert mb.film.mlp[2].weight.grad.abs().sum() > 0 and rb["grad_norm_film"] > 0


def test_validate_multi_ber_average_and_logging():
    """複数 BER の検証は各 BER の検証の単純平均であり，BER ごとの値と FiLM の勾配ノルムをログに記録する．"""
    hp = {**tr.METHODS["bfr_cae_c10"], **copy.deepcopy(tr.PRESETS["order012_screening"]["common"]),
          "train_ber_max": 0.1, "grad_clip": 1.0, "val_mask_seed": 1234, "latent_channels": 8, "method": "bfr_cae_c10"}
    model = load_model(CAEBerCond, latent_channels=8)
    _perturb_film(model)
    loader = [torch.rand(2, 3, 32, 32, generator=torch.Generator().manual_seed(i)) for i in range(2)]
    with torch.no_grad():
        res = tr.validate(model, loader, hp)
        single = {b: tr.epoch(model, loader, None, {**hp, "train_ber_max": b}) for b in hp["val_bers"]}
    assert res["loss"] == pytest.approx(np.mean([single[b]["loss"] for b in hp["val_bers"]]))
    for b in hp["val_bers"]:
        assert res[f"b{b:g}_loss"] == single[b]["loss"]
    assert res["b0_mse_hat_tilde"] == 0.0  # BER 0 では反転経路もクリーン経路と同じ（p = 0）
    names = tr._log_names(hp)
    assert "val_b0.05_loss" in names and "train_grad_norm_film" in names
    assert len(tr._log_row(1, 1e-4, 0.0, {}, res, hp)) == len(names)
    assert "val_b0.05_loss" not in tr._log_names(tr.METHODS["bfr_cae_fixed_xor"])


def test_evaluate_condition_changes_only_decoder_input():
    """評価の条件入力（cond）を変えても反転マスクは同じであり，CAE の結果は変わらず，C10 の結果のみ変わる．"""
    assert ev.decoder_ber(0.03) == 0.03 and ev.decoder_ber(0.03, "fixed:0.05") == 0.05
    assert ev.decoder_ber(0.03, "reverse") == pytest.approx(0.07)
    with pytest.raises(ValueError):
        ev.decoder_ber(0.03, "unknown")
    data = [torch.rand(3, 104, 104, generator=torch.Generator().manual_seed(i)) for i in range(2)]  # MS-SSIM は 96 画素超が必要
    cae, c10 = _pair()
    _perturb_film(c10)
    r_true, r_fixed = (ev.evaluate_ber(cae, data, 0.05, 0, c) for c in (None, "fixed:0.0"))
    assert r_true["psnr"] == r_fixed["psnr"]
    r_true, r_fixed = (ev.evaluate_ber(c10, data, 0.05, 0, c) for c in (None, "fixed:0.0"))
    assert r_true["decoder_p"] == 0.05 and r_fixed["decoder_p"] == 0.0
    assert r_true["psnr"] != r_fixed["psnr"]
    assert r_true["per_image"][0]["psnr_hat_tilde"] != r_fixed["per_image"][0]["psnr_hat_tilde"]


def test_presets_and_dirnames():
    """order_012 の条件は A / B / C の 3 手法で，既存手法と衝突しない出力先に保存する．"""
    for name, epochs, seeds in (("order012_screening", 100, [0]), ("order012_main", 200, [0, 1, 2])):
        preset = tr.PRESETS[name]
        assert preset["search_space"]["methods"] == ["bfr_cae_multi_xor", "bfr_cae_c10", "bfr_cae_c10_const"]
        assert preset["common"]["epochs"] == epochs and preset["search_space"]["seeds"] == seeds
        assert preset["output_root"] == "ex0017_div2k_bfr_cae_c10"
        assert preset["common"]["val_bers"] == [0.0, 0.05, 0.1]
    for m in ("bfr_cae_multi_xor", "bfr_cae_c10", "bfr_cae_c10_const"):
        assert tr.method_variants(m, {}) == [({}, None)]
        assert tr.METHODS[m]["bsc_grad"] == "xor" and tr.METHODS[m]["objective"] == "average"
