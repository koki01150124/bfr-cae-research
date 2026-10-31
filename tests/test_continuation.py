"""200 エポックへの継続学習の準備（prepare_continuation.py）のテスト（order_007）．

- 複製元の run は変更されず，複製先に継続用と 100 エポック時点の保存用の 2 系統のファイルが置かれる．
- 複製先での継続学習は複製元でそのまま継続した場合と一致し，保存用のファイルは上書きされない．
- 複製済みの run は再複製せず照合のみ行い，不備（未完了の複製元，保存用ファイルの変更，複製元の変更）を検出する．
"""

import json

import pytest
import torch

import prepare_continuation as pc
from data import load_dataloader
from model import CAE
from test_validation import _hp, cpu_only  # noqa: F401
from train import train


def _source_run(tmp_path, epochs=2):
    """epochs エポックまで学習した小さな run を作り，(run ディレクトリ, hp) を返す．"""
    hp, src = _hp("bfr_cae_fixed_flip_xor", tmp_path), tmp_path / "src" / "run"
    train(src, CAE, load_dataloader, epochs, 4, 0, hp)
    return src, hp


def _digests(d):
    """ディレクトリ内の全ファイルの SHA-256 を返す．"""
    return {p.name: pc.sha256(p) for p in sorted(d.iterdir())}


def test_seed_copies_and_keeps_source(tmp_path, cpu_only, monkeypatch):  # noqa: F811
    """複製先に継続用・保存用のファイルが元と同一内容で置かれ，複製元は変更されない．"""
    monkeypatch.setattr(pc, "SOURCE_EPOCH", 2)
    src, _ = _source_run(tmp_path)
    before, dst = _digests(src), tmp_path / "dst" / "run"
    assert pc.seed_run(src, dst) == "seeded"
    assert _digests(src) == before
    for src_name, dst_name in pc.COPY_MAP:
        assert pc.sha256(dst / dst_name) == before[src_name]
    assert not dst.with_name("run.tmp").exists()
    assert pc.seed_run(src, dst) == "verified"


def test_continuation_in_copy_equals_in_place(tmp_path, cpu_only, monkeypatch):  # noqa: F811
    """複製先で 2→4 エポック継続した結果は，複製元のコピーでそのまま継続した結果と一致し，保存用は残る．"""
    monkeypatch.setattr(pc, "SOURCE_EPOCH", 2)
    src, hp = _source_run(tmp_path)
    ref = tmp_path / "ref"
    import shutil
    shutil.copytree(src, ref)
    dst = tmp_path / "dst" / "run"
    pc.seed_run(src, dst)
    src_digests = _digests(src)
    train(ref, CAE, load_dataloader, 4, 4, 0, hp, save_epochs=(3, 4))
    train(dst, CAE, load_dataloader, 4, 4, 0, hp, save_epochs=(3, 4))
    assert _digests(src) == src_digests
    log_ref, log_dst = json.load(open(ref / "log.json")), json.load(open(dst / "log.json"))
    assert log_dst["epoch"] == [0, 1, 2, 3, 4]
    assert {k: v for k, v in log_dst.items() if k != "time_sec"} == {k: v for k, v in log_ref.items() if k != "time_sec"}
    log_src = json.load(open(src / "log.json"))
    assert all(log_dst[k][:3] == log_src[k] for k in log_src)
    a = torch.load(ref / "last_checkpoint.pth", weights_only=False)["model"]
    b = torch.load(dst / "last_checkpoint.pth", weights_only=False)["model"]
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert torch.load(dst / "checkpoint_epoch100.pth", weights_only=False)["epoch"] == 2
    hist = json.load(open(dst / "config.json"))["run_history"]
    assert [(h["requested_epochs"], h["resumed_from_epoch"]) for h in hist] == [(2, None), (4, 2)]
    assert pc.seed_run(src, dst) == "verified"  # 継続後も保存用ファイルと複製元は 100 エポック時点のまま


def test_rejects_incomplete_source(tmp_path, cpu_only, monkeypatch):  # noqa: F811
    """複製元が想定エポックまで学習されていなければ複製しない．"""
    monkeypatch.setattr(pc, "SOURCE_EPOCH", 3)
    src, _ = _source_run(tmp_path)
    with pytest.raises(RuntimeError):
        pc.seed_run(src, tmp_path / "dst" / "run")
    assert not (tmp_path / "dst" / "run").exists()


def test_detects_modified_snapshot_and_source(tmp_path, cpu_only, monkeypatch):  # noqa: F811
    """保存用ファイルや複製元が変更されていれば照合で検出し，記録の無い既存ディレクトリには複製しない．"""
    monkeypatch.setattr(pc, "SOURCE_EPOCH", 2)
    src, _ = _source_run(tmp_path)
    dst = tmp_path / "dst" / "run"
    pc.seed_run(src, dst)
    (dst / "best_model_ep100.pth").write_bytes(b"broken")
    with pytest.raises(RuntimeError):
        pc.seed_run(src, dst)
    (tmp_path / "dst" / "other").mkdir()
    with pytest.raises(RuntimeError):
        pc.seed_run(src, tmp_path / "dst" / "other")
    dst2 = tmp_path / "dst" / "run2"
    pc.seed_run(src, dst2)
    json.dump({}, open(src / "log.json", "w"))
    with pytest.raises(RuntimeError):
        pc.seed_run(src, dst2)


def test_source_layout():
    """Train BER = 0.1 は order_005 の run，それ以外は order_006 の run を複製元とし，複製先は ex0014 である．"""
    assert pc.source_dir("bfr_cae_fixed_xor", 0.1, 0) == pc.OUT_005 / "bfr_cae_fixed_xor/lc128_lr0.0001_ber0.1_bs32/0"
    assert pc.source_dir("bfr_cae_fixed_flip_xor", 0.03, 2) == \
        pc.OUT_006 / "bfr_cae_fixed_flip_xor/lc128_lr0.0001_ber0.03_bs32/2"
    assert pc.OUT_007.name == "ex0014_div2k_bfr_cae_ep200"
    assert len(pc.TRAIN_BERS) * len(pc.METHODS) * len(pc.SEEDS) == 60
