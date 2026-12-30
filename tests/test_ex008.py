"""order_030（ex008）の，Encoder と V を固定した Decoder の追加学習のテスト．"""

import sys
from pathlib import Path

import pytest
import torch

EX008_DIR = Path(__file__).resolve().parents[1] / "programs" / "ex008_div2k_vpcae_decoder_ft"
_saved_path, _saved_modules = list(sys.path), dict(sys.modules)
sys.path.append(str(EX008_DIR))
from ft_common import c3, ev7, t3, v3  # noqa: E402

md = c3.load_external("model", EX008_DIR)
# 他のテストが用いる同名のモジュール（model，train など）と検索パスを元に戻す
sys.path[:] = _saved_path
for _name in ("model", "train", "data", "evaluate"):
    sys.modules.pop(_name, None)
    if _name in _saved_modules:
        sys.modules[_name] = _saved_modules[_name]


@pytest.fixture(scope="module")
def model():
    """2 bpp，seed 0 のモデル（CPU）．"""
    return md.load_model(seed=0, dt=128)


def test_initial_output_equals_two_stage_vpcae(model):
    """追加学習の前は，ex003 の Decoder に V a を入力した結果と一致することを確かめる．"""
    x = torch.rand(1, 3, 64, 64) * 255
    y, zq = model(x)
    ae = v3.load_trained_ae("theis", 0, "cpu")
    P = torch.load(ev7.vp_dir(128, 0) / "patterns.pt", map_location="cpu")
    z = ae.encode(x)
    A, _ = v3.bcd_encode(z.permute(0, 2, 3, 1).reshape(-1, 96), P)
    ref = ae.decode((A @ P["V"].T).reshape(1, 8, 8, 96).permute(0, 3, 1, 2))
    assert y.shape == x.shape and zq.shape == z.shape
    assert torch.allclose(y, ref, atol=1e-2)


def test_only_decoder_is_updated(model):
    """1 回の更新で Decoder だけが変わり，Encoder と V が変わらないことを確かめる．"""
    before = {k: v.clone() for k, v in model.state_dict().items()}
    x = torch.rand(2, 3, 64, 64) * 255
    t3.iteration(model, x, x, torch.optim.Adam(model.decoder_parameters(), lr=1e-4))
    changed = {k for k, v in model.state_dict().items() if not torch.equal(v, before[k])}
    assert changed and all(k.startswith("ae.decoder.") for k in changed)
