"""order_006 のテスト：Train BER ごとの独立 run における BER の適用，2 手法の乱数系列の対応，Test BER のマスク．"""

import json
from pathlib import Path

import pytest
import torch

import evaluate
from data import SyntheticImages, load_dataloader
from model import CAE, flip_bits, load_model, sample_flip_mask
from test_bsc_objective import _hp as _hp_method
from train import PROJECT_ROOT, _check_protocol, epoch, hparam_dirname, parse_args, train

METHODS_006 = ["bfr_cae_fixed_xor", "bfr_cae_fixed_flip_xor"]
BERS_006 = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09]
CONFIG_006 = PROJECT_ROOT / "outputs" / "ex0013_div2k_bfr_cae_ber_matched" / "order006_config.json"
ORDER005_ROOT = PROJECT_ROOT / "outputs" / "ex0012_div2k_bfr_cae_obj_bsc"


def _hp(method, ber, tmp_path):
    """小さな PNG 構成に手法と Train BER を設定する．"""
    return {**_hp_method(method, tmp_path), "train_ber_max": ber}


@pytest.fixture
def cpu_only(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


@pytest.mark.parametrize("ber", [0.03, 0.07])
def test_train_and_val_use_train_ber(tmp_path, cpu_only, ber):
    """学習・検証の BER はどちらも Train BER に一致し，学習時の反転ビットの割合も Train BER に近い．"""
    hp = _hp("bfr_cae_fixed_flip_xor", ber, tmp_path)
    train(tmp_path / "run", CAE, load_dataloader, 2, 4, 0, hp)
    log = json.load(open(tmp_path / "run" / "log.json"))
    assert log["val_ber"] == [ber] * 3
    assert log["train_ber"][1:] == [ber] * 2
    n_bits = 8 * 8 * 4 * 4  # 画像 8 枚 x 潜在 (8, 4, 4)
    for ones in log["train_fp_mask_ones"][1:]:
        assert abs(ones / n_bits - ber) < 0.03
    cfg = json.load(open(tmp_path / "run" / "config.json"))
    assert cfg["train_ber_max"] == ber


def test_val_mask_fixed_by_val_mask_seed(tmp_path, cpu_only):
    """検証の反転マスクは val_mask_seed で決まり，2 手法で検証値が一致する（同一重みのとき）．"""
    res = {}
    for method in METHODS_006:
        hp = _hp(method, 0.05, tmp_path)
        _, val_loader = load_dataloader(0, 4, hp["data"])
        model = load_model(CAE, seed=0, latent_channels=8)
        with torch.no_grad():
            res[method] = [epoch(model, val_loader, None, hp) for _ in range(2)]
    a, b = res[METHODS_006[0]], res[METHODS_006[1]]
    assert a[0]["fp_mask_ones"] == a[1]["fp_mask_ones"] == b[0]["fp_mask_ones"] > 0
    assert a[0]["mse_flip"] == b[0]["mse_flip"] and a[0]["mse_clean"] == b[0]["mse_clean"]


@pytest.mark.parametrize("ber", [0.01, 0.05])
def test_two_methods_share_sequences_at_each_ber(tmp_path, cpu_only, ber):
    """同一 seed・同一 Train BER の 2 項 XOR と 1 項 XOR で，入力データ・反転マスク系列・初期検証値が一致する．"""
    logs = {}
    for method in METHODS_006:
        train(tmp_path / method, CAE, load_dataloader, 2, 4, 0, _hp(method, ber, tmp_path))
        logs[method] = json.load(open(tmp_path / method / "log.json"))
    a, b = logs[METHODS_006[0]], logs[METHODS_006[1]]
    assert a["train_fp_data"] == b["train_fp_data"]
    assert a["train_fp_mask_ones"] == b["train_fp_mask_ones"]
    assert a["val_loss"][0] != b["val_loss"][0]  # 目的関数が異なる（2 項 / 1 項）
    assert a["val_mse_clean"][0] == b["val_mse_clean"][0] and a["val_mse_flip"][0] == b["val_mse_flip"][0]


def test_mask_differs_between_bers():
    """同じ生成器状態でも BER が異なれば反転マスクは異なる（BER 間の対応は要求しない）．"""
    z = torch.zeros(2, 8, 4, 4)
    m1 = sample_flip_mask(z, 0.01, torch.Generator().manual_seed(0))
    m9 = sample_flip_mask(z, 0.09, torch.Generator().manual_seed(0))
    assert m9.sum() > m1.sum()


@pytest.mark.parametrize("ber", [0.0, 0.04])
def test_test_ber_mask_is_model_independent(ber):
    """Kodak 評価の反転マスクは (mask_seed, Test BER) のみで決まり，手計算と一致する（BER=0 は恒等）．"""
    dataset = SyntheticImages(2, 104, seed=3)  # MS-SSIM は 96 画素より大きい画像を要する
    for model_seed in [0, 1]:
        model = load_model(CAE, seed=model_seed, latent_channels=8).eval()
        res = evaluate.evaluate_ber(model, dataset, ber, mask_seed=0)
        gen = evaluate.mask_generator("cpu", 0, ber)
        with torch.no_grad():
            for i, per in enumerate(res["per_image"]):
                x = dataset[i].unsqueeze(0)
                x_hat, _, z_hat = model(x)
                z_tilde = flip_bits(z_hat, sample_flip_mask(z_hat, ber, gen), "abs") if ber > 0 else z_hat
                mse = (model.decode(z_tilde) - x).pow(2).mean().item()
                assert per["mse"] == pytest.approx(mse, rel=1e-6)
        if ber == 0.0:
            assert res["mse_hat_tilde"] == 0.0


def test_hparam_dirnames_distinct_and_match_order005():
    """10 条件の run ディレクトリ名は互いに異なり，BER=0.1 は order_005 のディレクトリ名と一致する．"""
    names = [hparam_dirname(128, 1e-4, b, 32) for b in BERS_006 + [0.1]]
    assert len(set(names)) == 10
    assert names[2] == "lc128_lr0.0001_ber0.03_bs32" and names[-1] == "lc128_lr0.0001_ber0.1_bs32"


@pytest.mark.skipif(not CONFIG_006.exists(), reason="order_006 の設定ファイルが無い")
def test_order006_config_and_order005_reuse():
    """order_006 の設定は 2 手法 x 9 BER x 3 seed で，BER=0.1 では order_005 の B / D と同一設定になる．"""
    space, common, _, _, _ = parse_args(["--config", str(CONFIG_006)])
    assert space["methods"] == METHODS_006 and space["train_ber_max"] == BERS_006 and space["seeds"] == [0, 1, 2]
    assert common["epochs"] == 100 and common["batch_size"] == 32 and common["data"]["num_workers"] == 8
    from train import METHODS
    for method in METHODS_006:
        for seed in [0, 1, 2]:
            run_dir = ORDER005_ROOT / method / "lc128_lr0.0001_ber0.1_bs32" / str(seed)
            if not run_dir.exists():
                pytest.skip("order_005 の run が無い")
            hp = {**common, **METHODS[method], "method": method, "latent_channels": 128, "lr": 1e-4,
                  "train_ber_max": 0.1, "bpp": 2.0}
            _check_protocol(Path(run_dir), hp)  # 設定が異なれば例外
