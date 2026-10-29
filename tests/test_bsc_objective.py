"""order_005 のテスト：BSC の勾配方式（Abs / 代数的 XOR），1 項損失，学習用反転マスクの対応．"""

import json

import pytest
import torch
import torch.nn.functional as F

from data import SyntheticImages, load_dataloader
from model import CAE, bsc, flip_bits, load_model, sample_flip_mask
from test_validation import _hp as _hp_base
from train import METHODS, iteration, loss_func, train

# (z, m) の組合せの順序: (0,0), (0,1), (1,0), (1,1)
Z = [0.0, 0.0, 1.0, 1.0]
M = [0.0, 1.0, 0.0, 1.0]


@pytest.mark.parametrize("mode,expected", [("abs", [0.0, -1.0, 1.0, 0.0]), ("xor", [1.0, -1.0, 1.0, -1.0])])
def test_bsc_forward_equal_backward_differs(mode, expected):
    """二値入力で順伝播は XOR に一致し，逆伝播は abs: [0,-1,+1,0]，xor: [+1,-1,+1,-1]．"""
    z = torch.tensor(Z, requires_grad=True)
    m = torch.tensor(M)
    out = flip_bits(z, m, mode)
    assert out.tolist() == [0.0, 1.0, 1.0, 0.0]
    out.sum().backward()
    assert z.grad.tolist() == expected


def test_bsc_modes_forward_identical_on_random_bits():
    """ランダムな二値テンソルでも両方式の順伝播はビット単位で一致する．"""
    g = torch.Generator().manual_seed(0)
    z = torch.randint(0, 2, (4, 32, 8, 8), generator=g).float()
    m = sample_flip_mask(z, 0.3, torch.Generator().manual_seed(1))
    assert torch.equal(flip_bits(z, m, "abs"), flip_bits(z, m, "xor"))


@pytest.mark.parametrize("mode", ["abs", "xor"])
def test_bsc_p0_is_identity_with_unit_grad(mode):
    """p=0 では両方式とも恒等写像であり，勾配は +1 となる．"""
    z = torch.tensor(Z, requires_grad=True)
    out = bsc(z, 0.0, mode=mode)
    out.sum().backward()
    assert out.tolist() == Z and z.grad.tolist() == [1.0] * 4


def test_unknown_bsc_mode_raises():
    """未知の方式は例外．"""
    with pytest.raises(ValueError):
        flip_bits(torch.zeros(2), torch.zeros(2), "ste")


def test_flip_only_loss_hand_computed():
    """x=0，x_hat=0.1，x_tilde=0.3 のとき 1 項損失は 0.09（x_hat に依存しない）．"""
    x = torch.zeros(2, 3, 8, 8)
    out = {"x_hat": torch.full_like(x, 0.1), "x_tilde": torch.full_like(x, 0.3)}
    assert loss_func(out, x, "flip").item() == pytest.approx(0.09)
    out["x_hat"] = torch.full_like(x, 0.7)
    assert loss_func(out, x, "flip").item() == pytest.approx(0.09)


def _grads_with_fixed_mask(objective, mode, seed=0):
    """同じ重み・入力・マスクで iteration と同じ損失の勾配を手計算で求める．"""
    model = load_model(CAE, seed=0, latent_channels=8)
    x = SyntheticImages(2, 32, seed=1).images
    x_hat, _, z_hat = model(x)
    mask = sample_flip_mask(z_hat, 0.2, torch.Generator().manual_seed(seed))
    x_tilde = model.decode(flip_bits(z_hat, mask, mode))
    loss = {"flip": F.mse_loss(x_tilde, x), "average": (F.mse_loss(x_hat, x) + F.mse_loss(x_tilde, x)) / 2}[objective]
    loss.backward()
    return model, x, loss.item(), [p.grad.clone() for p in model.encoder.parameters()], \
        [p.grad.clone() for p in model.decoder.parameters()]


@pytest.mark.parametrize("objective", ["average", "flip"])
@pytest.mark.parametrize("mode", ["abs", "xor"])
def test_iteration_matches_manual_gradient(objective, mode):
    """iteration の損失と勾配（クリップ前）は，同じマスクで手計算した値と一致する．"""
    _, _, loss_ref, enc_ref, dec_ref = _grads_with_fixed_mask(objective, mode)
    model = load_model(CAE, seed=0, latent_channels=8)
    x = SyntheticImages(2, 32, seed=1).images
    opt = torch.optim.SGD(model.parameters(), lr=0.0)
    res = iteration(model, x, x, opt, objective, 0.2, 1e9, torch.Generator().manual_seed(0), mode)
    assert res["loss"] == pytest.approx(loss_ref, rel=1e-6)
    assert all(torch.allclose(a, p.grad, atol=1e-7) for a, p in zip(enc_ref, model.encoder.parameters()))
    assert all(torch.allclose(a, p.grad, atol=1e-7) for a, p in zip(dec_ref, model.decoder.parameters()))
    assert res["fp_mask_ones"] > 0 and res["mse_clean"] > 0 and res["mse_flip"] > 0


@pytest.mark.parametrize("objective", ["average", "flip"])
def test_bsc_mode_changes_only_encoder_gradient(objective):
    """同じマスクでは，BSC の方式は Decoder の勾配を変えず Encoder の勾配だけを変える．"""
    _, _, la, ea, da = _grads_with_fixed_mask(objective, "abs")
    _, _, lx, ex, dx = _grads_with_fixed_mask(objective, "xor")
    assert la == lx
    assert all(torch.equal(a, b) for a, b in zip(da, dx))
    assert any(not torch.allclose(a, b) for a, b in zip(ea, ex))


def test_flip_only_ignores_clean_path_gradient():
    """1 項損失の勾配は MSE(x, x_tilde) のみから決まり，2 項損失とは異なる．"""
    _, _, _, ef, df = _grads_with_fixed_mask("flip", "abs")
    _, _, _, ea, da = _grads_with_fixed_mask("average", "abs")
    assert any(not torch.allclose(a, b) for a, b in zip(df, da))


def test_default_iteration_unchanged_for_abs_average():
    """既定の引数（Abs，大域乱数）の iteration は，従来の bsc を使った計算と一致する（条件 A の挙動の維持）．"""
    model = load_model(CAE, seed=0, latent_channels=8)
    x = SyntheticImages(2, 32, seed=1).images
    torch.manual_seed(5)
    with torch.no_grad():
        res = iteration(model, x, x, None, "average", 0.1)
    torch.manual_seed(5)
    with torch.no_grad():
        x_hat, _, z_hat = model(x)
        x_tilde = model.decode(bsc(z_hat, 0.1))
        ref = loss_func({"x_hat": x_hat, "x_tilde": x_tilde}, x, "average").item()
    assert res["loss"] == ref


def test_legacy_methods_unchanged():
    """既存手法の定義は変更しない（BSC 方式・マスク生成器のキーを持たない = Abs・大域乱数）．"""
    assert METHODS["cae"] == {"objective": "clean", "ber_sampling": "fixed"}
    assert METHODS["bfr_cae_fixed"] == {"objective": "average", "ber_sampling": "fixed"}
    assert METHODS["bfr_cae_uniform"] == {"objective": "average", "ber_sampling": "uniform"}


def _hp(method, tmp_path):
    """test_validation の小さな PNG 構成に，order_005 の手法設定を適用する．"""
    hp = _hp_base("bfr_cae_fixed", tmp_path)
    for k in ["objective", "ber_sampling", "bsc_grad", "train_mask_rng"]:
        hp.pop(k, None)
    return {**hp, **METHODS[method], "method": method}


@pytest.fixture
def cpu_only(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def test_new_methods_share_data_and_mask_sequences(tmp_path, cpu_only):
    """B / C / D の同一 seed では，初期の検証値・入力データ・反転マスクの系列がエポックごとに一致する．"""
    logs = {}
    for method in ["bfr_cae_fixed_xor", "bfr_cae_fixed_flip", "bfr_cae_fixed_flip_xor"]:
        train(tmp_path / method, CAE, load_dataloader, 3, 4, 0, _hp(method, tmp_path))
        logs[method] = json.load(open(tmp_path / method / "log.json"))
    ref = logs["bfr_cae_fixed_xor"]
    for log in logs.values():
        assert log["train_fp_data"] == ref["train_fp_data"]
        assert log["train_fp_mask_ones"] == ref["train_fp_mask_ones"]
        assert log["val_mse_clean"][0] == ref["val_mse_clean"][0]
    assert len(set(ref["train_fp_mask_ones"][1:])) == 3  # エポックごとに異なるマスク
    assert logs["bfr_cae_fixed_flip"]["train_loss"][1:] != ref["train_loss"][1:]


def test_dedicated_mask_generator_resume(tmp_path, cpu_only):
    """専用マスク生成器の状態もチェックポイントから復元され，再開と連続学習が一致する（num_workers=0）．"""
    hp = _hp("bfr_cae_fixed_flip_xor", tmp_path)
    train(tmp_path / "a", CAE, load_dataloader, 3, 4, 0, hp)
    train(tmp_path / "b", CAE, load_dataloader, 2, 4, 0, hp)
    train(tmp_path / "b", CAE, load_dataloader, 3, 4, 0, hp)
    la, lb = (json.load(open(tmp_path / d / "log.json")) for d in "ab")
    assert all(la[k] == lb[k] for k in la if k != "time_sec")
    assert "train_mask" in torch.load(tmp_path / "a" / "last_checkpoint.pth", weights_only=False)["rng"]


def test_legacy_log_names_have_no_fingerprint(tmp_path, cpu_only):
    """既存手法のログ項目は従来どおり（対応確認用の項目を追加しない）．"""
    hp = _hp_base("bfr_cae_fixed", tmp_path)
    train(tmp_path / "run", CAE, load_dataloader, 1, 4, 0, hp)
    log = json.load(open(tmp_path / "run" / "log.json"))
    assert not any(k.startswith("train_fp") for k in log)
    assert "train_mask" not in torch.load(tmp_path / "run" / "last_checkpoint.pth", weights_only=False)["rng"]
