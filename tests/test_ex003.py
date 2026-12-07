"""order_016（ex003）のテスト：再現実装との一致，学習率の判定，符号の読み書き，外部モジュールの読み込み．"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

EX003 = Path(__file__).resolve().parents[1] / "programs" / "ex003_kodak_vpcae_theis"
sys.path.insert(0, str(EX003))
import common  # noqa: E402

CAE_WEIGHT = common.THEIS_OUT / "CAE" / "0.01_96" / "0" / "final_model.pth"


def ex003(name):
    """ex003 のモジュールを別名で読み込む（他の実験の同名モジュールとの衝突を避ける）．"""
    return common.load_external(name, EX003)


def test_external_loading_restores_modules():
    """外部モジュールの読み込みの後，同名のモジュールが sys.modules に残らない．"""
    before = {k: sys.modules.get(k) for k in ("data", "model", "train")}
    common.theis("model")
    common.ex002("model")
    assert {k: sys.modules.get(k) for k in ("data", "model", "train")} == before


@pytest.mark.skipif(not CAE_WEIGHT.exists(), reason="再現 CAE の重みがない")
def test_theis_ae_matches_reproduction():
    """CAE の重みを読み込んだ Theis 構造の AE は，再現実装の Encoder / Decoder と同じ出力を返す．"""
    m = ex003("model")
    tm = common.theis("model")
    ae = m.load_cae_as_ae(CAE_WEIGHT).eval()
    state = torch.load(CAE_WEIGHT, map_location="cpu", weights_only=False)
    cae = tm.CAE(96, mean=(0.0,) * 3, std=(1.0,) * 3)
    cae.load_state_dict(state.get("model", state))
    cae.eval()
    x = torch.rand(1, 3, 64, 96) * 255
    with torch.no_grad():
        z_ref = cae.encoder(cae.normalize(x))
        z = ae.encode(x)
        assert torch.allclose(z, z_ref, atol=1e-4)
        zr = torch.round(z_ref)
        ref = cae.denormalize(cae.decoder(zr))
        assert torch.allclose(ae.decode(zr), ref, atol=1e-3)


@pytest.mark.parametrize("arch", ["theis", "3layer"])
def test_shapes(arch):
    """2 種類の構造は (B,3,H,W) → (B,96,H/8,W/8) → (B,3,H,W) となる．"""
    m = ex003("model")
    ae = m.load_model(m.MODEL_CLASSES[arch], seed=0, latent_channels=96)
    x = torch.rand(2, 3, 64, 80) * 255
    x_hat, z = ae(x)
    assert z.shape == (2, 96, 8, 10) and x_hat.shape == x.shape


def test_lr_rule():
    """学習率は，伸びが止まった時点か 800,000 更新で下げる．"""
    t = ex003("train")
    rising = [30 + 0.1 * i for i in range(20)]
    assert t.should_drop_lr(rising, 100_000) is None
    flat = rising[:10] + [rising[9] + 0.01] * 10
    assert t.should_drop_lr(flat, 100_000) == "plateau"
    assert t.should_drop_lr(rising, 800_000) == "deadline"
    assert t.should_drop_lr(rising[:5], 25_000) is None


def test_bits_roundtrip(tmp_path):
    """符号 a をファイルに書いて読み戻すと一致し，bpp は D̃/64 になる．"""
    v = ex003("vpcae")
    rng = np.random.default_rng(0)
    a = torch.from_numpy(rng.integers(0, 2, size=(96 * 64, 24))).float()
    path = tmp_path / "a.bin"
    nbytes = v.write_bits(a, path)
    assert torch.equal(v.read_bits(path, a.shape), a)
    assert nbytes * 8 / (768 * 512) == pytest.approx(24 / 64)
