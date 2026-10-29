"""train.py / evaluate.py の単体テスト（損失関数，指標，勾配経路，BER 抽出，保存・復元）．"""

import json

import numpy as np
import pytest
import torch

from data import SyntheticImages, load_dataloader
from evaluate import evaluate_ber
from model import CAE, load_model
from train import (METHODS, _batch_ber, iteration, loss_func, metrics_func, psnr_from_mse, train)


def test_loss_clean_and_average_hand_computed():
    """x=0，x_hat=0.1，x_tilde=0.3 のとき clean=0.01，average=(0.01+0.09)/2=0.05．"""
    x = torch.zeros(2, 3, 8, 8)
    out = {"x_hat": torch.full_like(x, 0.1), "x_tilde": torch.full_like(x, 0.3)}
    assert loss_func(out, x, "clean").item() == pytest.approx(0.01)
    assert loss_func(out, x, "average").item() == pytest.approx(0.05)
    with pytest.raises(ValueError):
        loss_func(out, x, "flip_only")


def test_psnr_values():
    """PSNR = 10 log10(1/MSE): 0.01 -> 20 dB，1e-4 -> 40 dB，0 は 1e-10 で下限処理して 100 dB．"""
    got = psnr_from_mse(torch.tensor([0.01, 1e-4, 0.0]))
    assert got.tolist() == pytest.approx([20.0, 40.0, 100.0], abs=1e-4)


def test_metrics_average_psnr_per_image():
    """PSNR は画像ごとの値の平均（平均 MSE の PSNR ではない）．"""
    x = torch.zeros(2, 3, 4, 4)
    x_hat = torch.stack([torch.full((3, 4, 4), 0.1), torch.full((3, 4, 4), 0.01)])
    m = metrics_func({"x_hat": x_hat, "x_tilde": x_hat}, x)
    assert m["mse_clean"] == pytest.approx((0.01 + 1e-4) / 2)
    assert m["psnr_clean"] == pytest.approx(30.0, abs=1e-4)
    assert m["mse_hat_tilde"] == 0.0


def _model_and_batch(c=8):
    model = load_model(CAE, seed=0, latent_channels=c)
    x = SyntheticImages(2, 32, seed=1).images
    return model, x


def test_bfr_ber0_equals_cae_loss():
    """BER=0 では x_tilde = x_hat のため，平均損失はクリーン損失に一致する．"""
    model, x = _model_and_batch()
    with torch.no_grad():
        a = iteration(model, x, x, None, "clean", 0.0)
        b = iteration(model, x, x, None, "average", 0.0)
    assert a["loss"] == pytest.approx(b["loss"])
    assert b["mse_hat_tilde"] == 0.0


def test_flip_path_gradient_reaches_encoder_only_for_bfr():
    """BFR-CAE は反転経路の勾配が Encoder に届き，CAE の勾配はクリーン損失のみから計算される．"""
    model, x = _model_and_batch()
    opt = torch.optim.SGD(model.parameters(), lr=0.0)
    torch.manual_seed(0)
    iteration(model, x, x, opt, "clean", 0.3)
    g_cae = [p.grad.clone() for p in model.encoder.parameters()]
    model.zero_grad()
    x_hat, _, _ = model(x)
    torch.nn.functional.mse_loss(x_hat, x).backward()
    assert all(torch.allclose(a, p.grad) for a, p in zip(g_cae, model.encoder.parameters()))

    torch.manual_seed(0)
    res = iteration(model, x, x, opt, "average", 0.3)
    g_bfr = [p.grad for p in model.encoder.parameters()]
    assert res["grad_norm_encoder"] > 0 and res["grad_norm_decoder"] > 0
    assert any(not torch.allclose(a, b) for a, b in zip(g_cae, g_bfr))


def test_nonfinite_loss_raises():
    """入力に NaN を含むと例外を送出する．"""
    model, x = _model_and_batch()
    x = x.clone()
    x[0, 0, 0, 0] = float("nan")
    with pytest.raises(RuntimeError):
        iteration(model, x, x, None, "clean", 0.0)


def test_batch_ber_sampling():
    """fixed は常に最大値，uniform は [0, max) に一様，検証時は常に最大値．"""
    rng = np.random.default_rng(0)
    fixed = {**METHODS["bfr_cae_fixed"], "train_ber_max": 0.1}
    uni = {**METHODS["bfr_cae_uniform"], "train_ber_max": 0.1}
    assert _batch_ber(fixed, True, rng) == 0.1
    assert _batch_ber(uni, False, rng) == 0.1
    s = np.array([_batch_ber(uni, True, rng) for _ in range(20000)])
    assert s.min() >= 0.0 and s.max() < 0.1
    assert s.mean() == pytest.approx(0.05, abs=0.002)


def _hp(method):
    return {**METHODS[method], "method": method, "latent_channels": 8, "lr": 1e-3, "train_ber_max": 0.1,
            "grad_clip": 1.0, "scheduler_factor": 0.3, "scheduler_patience": 3, "val_mask_seed": 0,
            "data": {"data_source": "synthetic", "patch_size": 32, "train_limit": 8, "val_limit": 2,
                     "num_workers": 0}}


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="GPU なし"))])
@pytest.mark.parametrize("method", ["cae", "bfr_cae_uniform"])
def test_resume_equals_continuous_training(tmp_path, method, device, monkeypatch):
    """2 エポック学習 -> 再開して 3 エポック目，は連続 3 エポックの学習と同一の結果になる．"""
    if device == "cpu":
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    hp = _hp(method)
    train(tmp_path / "a", CAE, load_dataloader, 3, 4, 0, hp)
    train(tmp_path / "b", CAE, load_dataloader, 2, 4, 0, hp)
    train(tmp_path / "b", CAE, load_dataloader, 3, 4, 0, hp)
    la, lb = (json.load(open(tmp_path / d / "log.json")) for d in "ab")
    assert la["epoch"] == lb["epoch"] == [0, 1, 2, 3]
    for k in la:
        if k != "time_sec":
            assert la[k] == lb[k], k
    sa, sb = (torch.load(tmp_path / d / "last_checkpoint.pth", weights_only=False) for d in "ab")
    assert all(torch.equal(sa["model"][k], sb["model"][k]) for k in sa["model"])
    assert sa["optimizer"]["state"][0]["step"] == sb["optimizer"]["state"][0]["step"]


def test_skip_when_done_and_checkpoint_roundtrip(tmp_path, monkeypatch, capsys):
    """学習済みならスキップし，保存した重みを読み込むと同一出力になる．"""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    hp = _hp("bfr_cae_fixed")
    train(tmp_path, CAE, load_dataloader, 1, 4, 0, hp)
    mtime = (tmp_path / "last_checkpoint.pth").stat().st_mtime
    train(tmp_path, CAE, load_dataloader, 1, 4, 0, hp)
    assert "[skip]" in capsys.readouterr().out
    assert (tmp_path / "last_checkpoint.pth").stat().st_mtime == mtime

    ckpt = torch.load(tmp_path / "last_checkpoint.pth", weights_only=False)
    m1 = CAE(latent_channels=8)
    m1.load_state_dict(ckpt["model"])
    m2 = load_model(CAE, tmp_path / "last_checkpoint.pth", seed=123, latent_channels=8)
    x = SyntheticImages(1, 32, seed=9).images
    with torch.no_grad():
        assert torch.equal(m1(x)[0], m2(x)[0])
    assert set(ckpt) >= {"model", "optimizer", "scheduler", "epoch", "rng"}


def test_evaluate_ber_paired_masks_and_p0():
    """p=0 で x_tilde = x_hat，同じ mask_seed なら同じ結果，bpp = C/64．"""
    model = load_model(CAE, seed=0, latent_channels=16)
    data = SyntheticImages(2, 128, seed=2)
    r0 = evaluate_ber(model, data, 0.0)
    assert r0["mse_hat_tilde"] == 0.0 and r0["bpp"] == 0.25
    a, b = evaluate_ber(model, data, 0.1, mask_seed=5), evaluate_ber(model, data, 0.1, mask_seed=5)
    assert a["mse"] == b["mse"] and a["mse_hat_tilde"] > 0
