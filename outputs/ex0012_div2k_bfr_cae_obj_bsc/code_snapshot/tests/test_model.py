"""model.py の単体テスト（二値化・Clip の STE，BSC，形状，bpp）．期待値は定義式から手計算で求める．"""

import pytest
import torch

from model import CAE, binarize, bpp_from_shapes, bsc, clip_ste, flip_bits, sample_flip_mask


def test_binarize_forward_threshold():
    """0.5 以上が 1，未満が 0 になる．"""
    z = torch.tensor([0.0, 0.2, 0.4999, 0.5, 0.5001, 1.0])
    assert binarize(z).tolist() == [0, 0, 0, 1, 1, 1]


def test_binarize_backward_is_identity():
    """STE: 上流勾配がそのまま入力へ流れる．"""
    z = torch.tensor([0.1, 0.7, 0.5], requires_grad=True)
    g = torch.tensor([3.0, -2.0, 0.5])
    binarize(z).backward(g)
    assert torch.equal(z.grad, g)


def test_clip_forward_and_backward():
    """順伝播は [0,1] へのクランプ，逆伝播は範囲外でも勾配 1．"""
    x = torch.tensor([-0.5, 0.0, 0.3, 1.0, 1.7], requires_grad=True)
    y = clip_ste(x)
    assert y.tolist() == pytest.approx([0.0, 0.0, 0.3, 1.0, 1.0])
    y.sum().backward()
    assert x.grad.tolist() == [1.0] * 5


@pytest.mark.parametrize("h,w", [(128, 128), (512, 768), (64, 96)])
@pytest.mark.parametrize("c", [16, 128])
def test_shapes_and_bpp(h, w, c):
    """潜在は (B, C, H/8, W/8)，二値，bpp = C/64．"""
    model = CAE(latent_channels=c).eval()
    with torch.no_grad():
        x_hat, z, z_hat = model(torch.rand(1, 3, h, w))
    assert x_hat.shape == (1, 3, h, w)
    assert z.shape == z_hat.shape == (1, c, h // 8, w // 8)
    assert set(z_hat.unique().tolist()) <= {0.0, 1.0}
    assert 0.0 <= x_hat.min() and x_hat.max() <= 1.0
    assert bpp_from_shapes(z_hat.shape, (1, 3, h, w)) == pytest.approx(c / 64)


def test_bpp_reference_values():
    """README の表: C=128 で 2 bpp，C=640 で 10 bpp．"""
    assert bpp_from_shapes((1, 128, 16, 16), (1, 3, 128, 128)) == 2.0
    assert bpp_from_shapes((1, 640, 64, 96), (1, 3, 512, 768)) == 10.0


def test_bsc_p0_returns_input():
    """p=0 では入力テンソルそのものを返す（勾配も恒等）．"""
    z = torch.randint(0, 2, (2, 4, 3, 3)).float()
    assert bsc(z, 0.0) is z


def test_bsc_p1_flips_all():
    """p=1 では全ビットが反転する．"""
    z = torch.randint(0, 2, (2, 8, 4, 4)).float()
    assert torch.equal(bsc(z, 1.0), 1 - z)


@pytest.mark.parametrize("p", [0.01, 0.1, 0.5])
def test_bsc_flip_rate_and_xor(p):
    """中間確率: 反転率が p に近く（二項分布の 5σ 以内），出力は z XOR m．"""
    n = 400_000
    z = torch.randint(0, 2, (n,)).float()
    gen = torch.Generator().manual_seed(0)
    mask = sample_flip_mask(z, p, gen)
    z_tilde = flip_bits(z, mask)
    assert torch.equal(z_tilde, (z.long() ^ mask.long()).float())
    rate = mask.mean().item()
    assert abs(rate - p) < 5 * (p * (1 - p) / n) ** 0.5


def test_bsc_generator_reproducible():
    """同じシードの乱数生成器からは同じ反転結果が得られる．"""
    z = torch.randint(0, 2, (1, 16, 8, 8)).float()
    a = bsc(z, 0.2, torch.Generator().manual_seed(3))
    b = bsc(z, 0.2, torch.Generator().manual_seed(3))
    assert torch.equal(a, b)


def test_flip_bits_gradient_is_sign():
    """|z - m| の勾配は sign(z - m): (0,0)->0, (1,0)->+1, (0,1)->-1, (1,1)->0（参照実装と同じ挙動）．"""
    z = torch.tensor([0.0, 1.0, 0.0, 1.0], requires_grad=True)
    m = torch.tensor([0.0, 0.0, 1.0, 1.0])
    flip_bits(z, m).sum().backward()
    assert z.grad.tolist() == [0.0, 1.0, -1.0, 0.0]


def test_invalid_ber_raises():
    """BER が [0,1] 外なら例外．"""
    with pytest.raises(ValueError):
        sample_flip_mask(torch.zeros(3), 1.5)
