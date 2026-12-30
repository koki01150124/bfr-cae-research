"""order_022（ex007）の二値 CAE とビット列の書き出しのテスト．"""

import sys
from pathlib import Path

import pytest
import torch

EX007_DIR = Path(__file__).resolve().parents[1] / "programs" / "ex007_div2k_theis_binary_cae"
# 他のテストが用いる同名のモジュール（model，train など）を退避してから読み込み，読み込み後に元へ戻す
_NAMES = ("model", "train", "data", "evaluate")
_saved_path, _saved = list(sys.path), {k: sys.modules.pop(k) for k in _NAMES if k in sys.modules}
sys.path.insert(0, str(EX007_DIR))
from model import LATENT_CHANNELS, TheisBinaryCAE, load_model, pack_bits, unpack_bits  # noqa: E402
from train import check_failure  # noqa: E402

sys.path[:] = _saved_path
for _name in _NAMES:
    sys.modules.pop(_name, None)
sys.modules.update(_saved)


@pytest.mark.parametrize("c", LATENT_CHANNELS)
def test_binary_latent_shape_and_values(c):
    """潜在が (B,C,H/8,W/8) の 0/1 になり，出力が入力と同じ形になることを確かめる．"""
    model = load_model(TheisBinaryCAE, seed=0, latent_channels=c)
    x = torch.rand(2, 3, 64, 96) * 255
    y, b = model(x)
    assert y.shape == x.shape
    assert b.shape == (2, c, 8, 12)
    assert set(b.unique().tolist()) <= {0.0, 1.0}


def test_ste_passes_gradient_to_encoder():
    """二値化を通しても Encoder に勾配が届くことを確かめる（STE）．"""
    model = load_model(TheisBinaryCAE, seed=0, latent_channels=16)
    y, _ = model(torch.rand(1, 3, 64, 64) * 255)
    y.mean().backward()
    assert model.ae.encoder.conv3.weight.grad.abs().sum() > 0


def test_pack_unpack_roundtrip():
    """ビット列への書き出しと読み戻しで符号が一致し，大きさが C×h×w ビットであることを確かめる．"""
    b = (torch.rand(1, 32, 64, 96) > 0.5).float()
    data = pack_bits(b)
    assert len(data) * 8 == 32 * 64 * 96
    assert torch.equal(unpack_bits(data, (32, 64, 96)), b)


def test_check_failure():
    """学習の失敗の判定（有限でない損失，0 エポック目より低い検証 PSNR が 3 エポック）を確かめる．"""
    ok = {"train_loss": [1.0, 0.5], "val_loss": [1.0, 0.5], "val_psnr": [10.0, 20.0]}
    assert check_failure(ok) is None
    assert check_failure({**ok, "train_loss": [1.0, float("nan")]}) is not None
    low = {"train_loss": [1] * 4, "val_loss": [1] * 4, "val_psnr": [10.0, 9.0, 9.5, 9.9]}
    assert check_failure(low) is not None
    assert check_failure({**low, "val_psnr": [10.0, 9.0, 10.5, 9.9]}) is None
