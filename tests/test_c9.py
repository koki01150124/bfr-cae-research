"""order_011（C9：クリーン経路を教師とする自己蒸留，C13：2 項損失の重みの対照）のテスト．

- decode_with_features の復元画像は decode と一致し，追加の学習可能パラメータは無い（推論経路は B0 と同じ）．
- distill_layer を指定し λ_distill = 0 とした B0 は，従来の B0（distill_layer なし）と損失・勾配・乱数消費が一致する．
- C9 の蒸留項は教師（クリーン特徴）に勾配を流さず，BER = 0 では 0 となる．
- C13 の w = 0.5 は B0 の 2 項損失と一致する．
- 既存手法のディレクトリ名は変わらず，手法固有のハイパーパラメータのみ接尾辞が付く．
"""

import copy

import pytest
import torch

import train as tr
from model import CAE, load_model


def _model_and_batch(seed=0):
    """小さな CAE と入力画像を作る．"""
    model = load_model(CAE, seed=seed, latent_channels=8)
    x = torch.rand(2, 3, 32, 32, generator=torch.Generator().manual_seed(seed))
    return model, x


def _grads(model):
    """全パラメータの勾配を連結して返す．"""
    return torch.cat([p.grad.flatten() for p in model.parameters()])


def test_decode_with_features_matches_decode():
    """どの層で特徴を取り出しても復元画像は decode と一致し，layer=5 の特徴は (B,128,H/4,W/4) である．"""
    torch.manual_seed(0)
    model = CAE(latent_channels=8).eval()
    z = (torch.rand(2, 8, 4, 4) > 0.5).float()
    for layer in range(len(model.decoder)):
        x, feat = model.decode_with_features(z, layer)
        assert torch.equal(x, model.decode(z))
    assert model.decode_with_features(z, tr.DISTILL_LAYER)[1].shape == (2, 128, 8, 8)  # 潜在 4x4 = 画像 32x32 の H/4
    with pytest.raises(ValueError):
        model.decode_with_features(z, len(model.decoder))


def test_b0_with_feature_logging_is_identical_to_b0():
    """distill_layer 指定・λ = 0 の B0 は，従来の B0 と損失・勾配・反転マスクの乱数消費が一致する．"""
    results, grads, gen_states = [], [], []
    for layer in (None, tr.DISTILL_LAYER):
        model, x = _model_and_batch()
        opt = torch.optim.SGD(model.parameters(), lr=0.0)  # 更新はせず勾配のみ比較する
        gen = torch.Generator().manual_seed(1)
        res = tr.iteration(model, x, x, opt, "average", 0.1, 1e9, gen, "xor", 0.5, 0.0, layer)
        results.append(res)
        grads.append(_grads(model))
        gen_states.append(gen.get_state())
    assert results[0]["loss"] == results[1]["loss"] == results[1]["loss_b0"]
    assert torch.equal(grads[0], grads[1]) and torch.equal(gen_states[0], gen_states[1])
    assert results[1]["mse_distill"] > 0 and "mse_distill" not in results[0]


def test_c9_distill_term_and_stop_gradient():
    """C9 の損失は L_B0 + λ L_distill であり，BER = 0 では蒸留項が 0 で B0 と同じ勾配になる．"""
    model, x = _model_and_batch()
    lam = 0.3
    gen = torch.Generator().manual_seed(1)
    res = tr.iteration(model, x, x, None, "average", 0.1, 1.0, gen, "xor", 0.5, lam, tr.DISTILL_LAYER)
    assert res["loss"] == pytest.approx(res["loss_b0"] + lam * res["mse_distill"], rel=1e-6)

    grads = []
    for lam_ in (0.0, lam):
        model, x = _model_and_batch()
        opt = torch.optim.SGD(model.parameters(), lr=0.0)
        tr.iteration(model, x, x, opt, "average", 0.0, 1e9, None, "xor", 0.5, lam_, tr.DISTILL_LAYER)
        grads.append(_grads(model))
    assert torch.equal(grads[0], grads[1])


def test_distill_loss_teacher_is_detached():
    """蒸留損失の勾配は生徒（反転経路）の特徴にのみ流れ，教師（クリーン経路）の特徴には流れない．"""
    clean = torch.randn(2, 4, 3, 3, requires_grad=True)
    noisy = torch.randn(2, 4, 3, 3, requires_grad=True)
    loss = tr.distill_loss(noisy, clean)
    loss.backward()
    assert clean.grad is None
    assert torch.allclose(noisy.grad, 2 * (noisy - clean).detach() / noisy.numel())


def test_c13_half_weight_equals_b0_and_weighting():
    """C13 の w = 0.5 は B0 と一致し，一般の w では w MSE_clean + (1-w) MSE_flip となる．"""
    x = torch.rand(2, 3, 8, 8)
    out = {"x_hat": torch.rand(2, 3, 8, 8), "x_tilde": torch.rand(2, 3, 8, 8)}
    b0 = tr.loss_func(out, x, "average")
    assert tr.loss_func(out, x, "weighted", 0.5) == pytest.approx(b0.item(), rel=1e-6)
    mc, mf = ((out["x_hat"] - x) ** 2).mean(), ((out["x_tilde"] - x) ** 2).mean()
    assert tr.loss_func(out, x, "weighted", 0.7).item() == pytest.approx((0.7 * mc + 0.3 * mf).item(), rel=1e-6)


def test_c13_trains_noisy_path():
    """C13 では反転経路にも勾配が流れる（objective="weighted" を学習時の反転経路の勾配の対象に含める）．"""
    grads = []
    for w in (1.0, 0.3):
        model, x = _model_and_batch()
        opt = torch.optim.SGD(model.parameters(), lr=0.0)
        tr.iteration(model, x, x, opt, "weighted", 0.1, 1e9, torch.Generator().manual_seed(1), "xor", w)
        grads.append(_grads(model))
    assert not torch.equal(grads[0], grads[1])


def test_no_extra_capacity_and_dirnames():
    """C9 / C13 は CAE と同じモデル（パラメータ数が同一）を用い，既存手法のディレクトリ名は変わらない．"""
    n_params = sum(p.numel() for p in CAE(128).parameters())
    assert n_params == 3_283_212
    assert tr.hparam_dirname(128, 1e-4, 0.05, 32) == "lc128_lr0.0001_ber0.05_bs32"
    assert tr.hparam_dirname(128, 1e-4, 0.05, 32, ("lam", 0.1)) == "lc128_lr0.0001_ber0.05_bs32_lam0.1"
    space = copy.deepcopy(tr.PRESETS["order011_screening"]["search_space"])
    assert tr.method_variants("bfr_cae_fixed_xor", space) == [({}, None)]
    assert [v[0]["distill_lambda"] for v in tr.method_variants("bfr_cae_c9", space)] == [0.03, 0.1, 0.3]
    assert [v[0]["clean_weight"] for v in tr.method_variants("bfr_cae_c13", space)] == [0.3, 0.7]


def test_log_names_and_monitor_keys():
    """distill_layer 指定時は loss_b0 と mse_distill を学習・検証の両方で記録し，指定しない既存手法は従来の項目のみ．"""
    hp = {**tr.METHODS["bfr_cae_c9"], **tr.PRESETS["order011_screening"]["common"]}
    names = tr._log_names(hp)
    for k in ("train_loss_b0", "val_loss_b0", "train_mse_distill", "val_mse_distill"):
        assert k in names
    assert "val_loss_b0" not in tr._log_names(tr.METHODS["bfr_cae_fixed_xor"])
    assert hp["scheduler_monitor"] == "loss_b0"


def test_evaluate_valid_checkpoint_selection(tmp_path):
    """評価するチェックポイントは checkpoint_epoch{NNN}.pth を優先し，無ければエポックが一致する last_checkpoint.pth とする．"""
    import evaluate_valid as ev
    torch.save({"epoch": 100}, tmp_path / "last_checkpoint.pth")
    assert ev.checkpoint_path(tmp_path, 100) == tmp_path / "last_checkpoint.pth"
    assert ev.checkpoint_path(tmp_path, 200) is None
    torch.save({"epoch": 100}, tmp_path / "checkpoint_epoch100.pth")
    assert ev.checkpoint_path(tmp_path, 100) == tmp_path / "checkpoint_epoch100.pth"
