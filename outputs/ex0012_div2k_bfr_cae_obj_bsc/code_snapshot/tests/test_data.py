"""data.py の単体テスト（公式 Train / Validation / Kodak の分割，取得手順の提示，Kodak の非使用）．"""

import numpy as np
import pytest
import torch
from PIL import Image

import data
from data import (DIV2K_TRAIN_DIR, DIV2K_VALID_DIR, KODAK_DIR, CenterCropMultiple, build_datasets,
                  div2k_valid_transform, kodak_dataset, list_div2k, load_dataloader)

needs_data = pytest.mark.skipif(
    not (DIV2K_TRAIN_DIR.exists() and DIV2K_VALID_DIR.exists() and KODAK_DIR.exists()), reason="実データなし")


def make_png_dir(path, names, size=(48, 40)):
    """テスト用に乱数画像の PNG を作成する．

    Args:
        path (Path): 作成先ディレクトリ．
        names (list[str]): ファイル名．
        size (tuple[int, int]): (幅, 高さ)．
    Returns:
        Path: 作成先ディレクトリ．
    """
    path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(len(names))
    for n in names:
        Image.fromarray(rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)).save(path / n)
    return path


@needs_data
def test_official_split_counts_names_and_no_overlap():
    """Train は 0001-0800，Validation は 0801-0900，Test は kodim01-24 で，ファイル名に重複がない．"""
    train_set, val_set = build_datasets({"data_source": "div2k", "patch_size": 128})
    train_names = [f.name for f in train_set.files]
    val_names = [f.name for f in val_set.files]
    kodak_names = [f.name for f in kodak_dataset().files]
    assert train_names == [f"{i:04d}.png" for i in range(1, 801)]
    assert val_names == [f"{i:04d}.png" for i in range(801, 901)]
    assert kodak_names == [f"kodim{i:02d}.png" for i in range(1, 25)]
    assert not set(train_names) & set(val_names)
    assert {f.resolve() for f in train_set.files}.isdisjoint({f.resolve() for f in val_set.files})


@needs_data
def test_real_shapes():
    """学習パッチは (3,128,128)，検証画像は 8 の倍数に切り出され，Kodak は全体画像．"""
    train_set, val_set = build_datasets({"data_source": "div2k", "patch_size": 128, "train_limit": 2, "val_limit": 3})
    assert train_set[0].shape == (3, 128, 128)
    for i in range(3):
        _, h, w = val_set[i].shape
        assert h % 8 == 0 and w % 8 == 0 and h > 1000 and w > 1000
    assert tuple(kodak_dataset(limit=1)[0].shape[1:]) in {(512, 768), (768, 512)}


def test_missing_dir_shows_official_instructions(tmp_path):
    """未配置なら公式 URL と配置先を示して FileNotFoundError を送出する．"""
    with pytest.raises(FileNotFoundError, match="data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip"):
        list_div2k(tmp_path / "none", "valid")


def test_count_mismatch_raises_without_limit(tmp_path):
    """limit を指定しない場合は公式の枚数（100 枚）と一致しなければ例外．"""
    d = make_png_dir(tmp_path / "v", ["0801.png", "0802.png"])
    with pytest.raises(ValueError, match="100"):
        list_div2k(d, "valid")
    assert len(list_div2k(d, "valid", limit=1)) == 1


def test_center_crop_multiple_of_8(tmp_path):
    """検証の前処理は中央を 8 の倍数に切り出し，決定論的である．"""
    img = Image.fromarray(np.random.default_rng(0).integers(0, 256, (1404, 2040, 3), dtype=np.uint8))
    assert CenterCropMultiple(8)(img).size == (2040, 1400)
    tf = div2k_valid_transform()
    assert torch.equal(tf(img), tf(img))
    assert div2k_valid_transform(256)(img).shape == (3, 256, 256)


def test_dataloader_never_reads_kodak(tmp_path, monkeypatch):
    """load_dataloader は DIV2K の Train / Validation のみを読み，Kodak を読まない．"""
    def forbidden(*args, **kwargs):
        raise AssertionError("Kodak が学習経路から読み込まれた")
    monkeypatch.setattr(data, "list_kodak", forbidden)
    monkeypatch.setattr(data, "kodak_dataset", forbidden)
    cfg = {"data_source": "div2k", "patch_size": 32, "train_limit": 4, "val_limit": 2,
           "div2k_train_dir": make_png_dir(tmp_path / "t", [f"{i:04d}.png" for i in range(1, 5)], (64, 64)),
           "div2k_valid_dir": make_png_dir(tmp_path / "v", ["0801.png", "0802.png"], (50, 42))}
    train_loader, val_loader = load_dataloader(0, 2, cfg)
    assert next(iter(train_loader)).shape == (2, 3, 32, 32)
    assert next(iter(val_loader)).shape == (1, 3, 40, 48)
    assert all(f.parent.name == "v" for f in val_loader.dataset.files)


def test_synthetic_is_deterministic():
    """合成画像は seed で決まる．"""
    cfg = {"data_source": "synthetic", "patch_size": 32, "train_limit": 3, "val_limit": 1}
    a, _ = build_datasets(cfg, seed=0)
    b, _ = build_datasets(cfg, seed=0)
    assert torch.equal(a.images, b.images) and a.images.shape == (3, 3, 32, 32)
