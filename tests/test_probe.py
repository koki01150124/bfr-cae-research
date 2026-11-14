"""予備実験 P1〜P3（order_010）のテスト．

- ビット単位の検出指標（PR-AUC，ROC-AUC，閾値ごとの指標）が sklearn と一致する．
- 評価用の反転マスクが evaluate.py（bsc + mask_generator）と同一で，BER = 0 では乱数を消費しない．
- 再符号化のスコア s > 0.5 が bin(E(D(z))) != z と同値であり，閾値 1 では補正が起きない．
- 単一ビット反転の集計（距離ごとの割合，抽出の偏りのなさ）と，検出器の入出力の形状．
"""

import numpy as np
import pytest
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

import flip_detector as fd
import probe_reencode as pr
import probe_single_flip as ps
from evaluate import mask_generator
from model import CAE, bsc
from probe_common import BinnedDetection, eval_masks, sample_mask


def _binned_scores(n=20000, bins=100, seed=0):
    """区間の中央の値をとるスコアと，スコアと相関のあるラベルを作る．"""
    rng = np.random.default_rng(seed)
    label = rng.random(n) < 0.1
    raw = np.clip(rng.normal(0.3 + 0.3 * label, 0.15), 0, 0.999)
    score = (np.floor(raw * bins) + 0.5) / bins
    return score, label


def test_binned_detection_matches_sklearn():
    """区間に量子化したスコアでは，PR-AUC と ROC-AUC が sklearn の値と一致する．"""
    score, label = _binned_scores()
    det = BinnedDetection(num_bins=100)
    det.update(torch.tensor(score), torch.tensor(label))
    s = det.summary()
    assert s["roc_auc"] == pytest.approx(roc_auc_score(label, score), abs=1e-9)
    assert s["pr_auc"] == pytest.approx(average_precision_score(label, score), abs=1e-9)
    assert s["positive_rate"] == pytest.approx(label.mean())


def test_binned_detection_threshold_metrics():
    """閾値ごとの適合率・再現率が直接の計算と一致し，F1 最大の閾値は閾値の候補のいずれかである．"""
    score, label = _binned_scores()
    det = BinnedDetection(num_bins=100)
    det.update(torch.tensor(score), torch.tensor(label))
    for t in (0.3, 0.5, 0.7):
        pred = score >= t
        m = det.at(t)
        assert m["precision"] == pytest.approx((pred & label).sum() / pred.sum())
        assert m["recall"] == pytest.approx((pred & label).sum() / label.sum())
    best = det.best_f1()
    assert best["f1"] >= max(det.at(t)["f1"] for t in (0.3, 0.5, 0.7)) - 1e-12


def test_eval_masks_match_evaluate_bsc():
    """sample_mask による受信潜在は evaluate.py の bsc(z, p, mask_generator(...)) と同一である．"""
    z = (torch.rand(1, 8, 6, 5, generator=torch.Generator().manual_seed(0)) > 0.5).float()
    for ber in (0.05, 0.1):
        gen_a, gen_b = eval_masks("cpu", 0, ber), mask_generator("cpu", 0, ber)
        for _ in range(3):  # 画像順に同じ系列となる
            ours = (z + sample_mask(z, ber, gen_a)) % 2
            assert torch.equal(ours, bsc(z, ber, gen_b, mode="xor"))
    assert eval_masks("cpu", 0, 0.0) is None and sample_mask(z, 0.0, None).sum() == 0


def test_reencode_score_and_identity_correction():
    """s > 0.5 は再符号化の不一致と同値であり，閾値 1 では補正が起きず PSNR が変わらない．"""
    torch.manual_seed(0)
    model = CAE(latent_channels=8).eval()
    x = torch.rand(1, 3, 32, 32)
    z_hat = (model.encoder(x) >= 0.5).float()
    s, x_rec = pr.reencode_score(model, z_hat)
    mismatch = (model.encoder(model.decode(z_hat)) >= 0.5).float() != z_hat
    assert torch.equal(s > 0.5, mismatch)
    traj = pr.correction_trajectory(model, x, z_hat, z_hat, s, x_rec, tau=1.0, t_max=2)
    assert traj["n_flipped"] == [0, 0] and len(set(traj["psnr"])) == 1 and traj["bit_errors"] == [0, 0, 0]


def test_flip_stats_fractions():
    """反転位置のブロックのみに誤差があれば frac_r0 = 1，一様な誤差なら各半径の割合は面積比となる．"""
    h = w = 16 * 8
    err = torch.zeros(2, h, w)
    err[0, 5 * 8:6 * 8, 7 * 8:8 * 8] = 1.0
    err[1] = 1.0
    energy, frac, crops = ps.flip_stats(err, np.array([5, 5]), np.array([7, 7]), margin=2)
    assert energy[0] == pytest.approx(64) and np.allclose(frac[0], 1.0)
    expected = [((2 * r + 1) * 8) ** 2 / (h * w) for r in range(3)]
    assert np.allclose(frac[1], expected) and crops.shape == (2, 40, 40)


def test_sample_flips_balanced():
    """抽出はチャネルごとに同数で，位置は端から margin ブロック以上内側にある．"""
    f = ps.sample_flips(num_images=3, channels=8, h=20, w=24, per_channel=5, margin=4, seed=0)
    assert f.shape == (3 * 8 * 5, 4)
    assert all((f[f[:, 0] == k][:, 1] == c).sum() == 5 for k in range(3) for c in range(8))
    assert f[:, 2].min() >= 4 and f[:, 2].max() < 16 and f[:, 3].min() >= 4 and f[:, 3].max() < 20


def test_flip_detector_shapes_and_update():
    """検出器は潜在と同じ形状のロジットを返し，1 回の更新で損失が計算・更新される．"""
    torch.manual_seed(0)
    det = fd.FlipDetector(latent_channels=8, width=16, dilations=(1, 2))
    z = (torch.rand(2, 8, 10, 12) > 0.5).float()
    mask = (torch.rand(2, 8, 10, 12) < 0.1).float()
    opt = torch.optim.Adam(det.parameters(), lr=1e-3)
    res, logits = fd.iteration(det, (z + mask) % 2, mask, opt)
    assert logits.shape == z.shape and np.isfinite(res["loss"]) and 0 <= res["positive_rate"] <= 1
