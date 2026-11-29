"""order_013：データの読み込み（ex001 の data.py を読み取り専用で再利用）と，評価用のパディング，特徴量用のパッチ抽出．

データの役割:
    Train      : DIV2K 公式 Train HR 800 枚．AE / CAE の学習（ex001 と同じ前処理：1 エポックに各画像 1 枚の
                 RandomCrop(128) -> 左右反転 -> 上下反転）．特徴量行列 Z は 0001-0700，held-out 特徴量は 0701-0800 から作る．
    Validation : DIV2K 公式 Validation HR 100 枚．学習中の検証は ex001 と同じ中央切り出し（8 の倍数）．
                 最終評価は画像全体を 8 の倍数まで反射パディングして符号化し，復元後に元の大きさへ切り戻す．
Kodak24 は用いない．
"""

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image

from model import DOWNSAMPLE, import_ex001

ex001_data = import_ex001("data")
DIV2K_TRAIN_DIR = ex001_data.DIV2K_TRAIN_DIR
DIV2K_VALID_DIR = ex001_data.DIV2K_VALID_DIR
FEATURE_TRAIN_RANGE = (0, 700)     # 特徴量行列 Z の抽出元（Train のファイル名順の添字．0001-0700）
FEATURE_HELDOUT_RANGE = (700, 800)  # held-out 特徴量の抽出元（0701-0800）


def load_dataloader(seed=0, batch_size=32, cfg=None):
    """学習・検証用データローダを構築する（ex001 の load_dataloader と同一）．

    Args:
        seed (int): シャッフル・データ拡張の乱数シード．
        batch_size (int): 学習時のミニバッチサイズ（検証は 1）．
        cfg (dict): ex001 のデータ設定（data_source, patch_size, num_workers など）．
    Returns:
        tuple[DataLoader, DataLoader]: train_dataloader, test_dataloader．各バッチは (B,3,H,W) の画像．
    """
    return ex001_data.load_dataloader(seed, batch_size, cfg)


def list_valid(limit=None):
    """DIV2K Validation の画像ファイル一覧を返す．

    Args:
        limit (int | None): 先頭から使用する枚数．
    Returns:
        list[Path]: ファイルパス（名前順）．
    """
    return ex001_data.list_div2k(DIV2K_VALID_DIR, "valid", limit)


def list_train(limit=None):
    """DIV2K Train の画像ファイル一覧を返す．

    Args:
        limit (int | None): 先頭から使用する枚数．
    Returns:
        list[Path]: ファイルパス（名前順）．
    """
    return ex001_data.list_div2k(DIV2K_TRAIN_DIR, "train", limit)


def load_image(path):
    """画像を [0,1] のテンソルとして読み込む．

    Args:
        path (str | Path): 画像ファイル．
    Returns:
        torch.Tensor: 形状 (3,H,W)，値域 [0,1]．
    """
    return T.ToTensor()(Image.open(path).convert("RGB"))


def pad_to_multiple(x, multiple=DOWNSAMPLE):
    """画像の右端と下端を反射パディングし，高さ・幅を multiple の倍数にする．

    Args:
        x (torch.Tensor): 画像．形状 (B,3,H,W)．
        multiple (int): 倍数．
    Returns:
        tuple[torch.Tensor, tuple[int, int]]: パディング後の画像 (B,3,H',W')，元の (H, W)．
    """
    h, w = x.shape[-2:]
    ph, pw = (-h) % multiple, (-w) % multiple
    if ph == 0 and pw == 0:
        return x, (h, w)
    return F.pad(x, (0, pw, 0, ph), mode="reflect"), (h, w)


def crop_to(x, size):
    """パディングした画像を元の大きさに切り戻す（左上を基準とする）．

    Args:
        x (torch.Tensor): 画像．形状 (B,3,H',W')．
        size (tuple[int, int]): 元の (H, W)．
    Returns:
        torch.Tensor: 形状 (B,3,H,W)．
    """
    return x[..., :size[0], :size[1]]


def sample_patches(files, patches_per_image, patch_size, seed):
    """各画像からランダムな位置のパッチを切り出す（反転などの拡張は行わない）．

    Args:
        files (list[Path]): 画像ファイル．
        patches_per_image (int): 1 枚あたりのパッチ数．
        patch_size (int): パッチの一辺．
        seed (int): 切り出し位置の乱数シード．
    Returns:
        tuple[torch.Tensor, list[dict]]: パッチ (P,3,patch,patch)，各パッチの出所（file, top, left）．
    """
    rng = np.random.default_rng(seed)
    patches, sources = [], []
    for path in files:
        img = load_image(path)
        h, w = img.shape[-2:]
        for _ in range(patches_per_image):
            top, left = int(rng.integers(0, h - patch_size + 1)), int(rng.integers(0, w - patch_size + 1))
            patches.append(img[:, top:top + patch_size, left:left + patch_size].clone())  # 元画像を保持しない
            sources.append({"file": path.name, "top": top, "left": left})
    return torch.stack(patches), sources


def latent_to_rows(z):
    """潜在テンソルを空間位置ごとの特徴量の行列に変換する（行が 1 本の特徴量 z_n）．

    Args:
        z (torch.Tensor): 潜在．形状 (B,D,h,w)．
    Returns:
        torch.Tensor: 形状 (B*h*w, D)．行の順序は (b, y, x) の辞書式順序．
    """
    b, d, h, w = z.shape
    return z.permute(0, 2, 3, 1).reshape(b * h * w, d)


def rows_to_latent(rows, shape):
    """latent_to_rows の逆変換．

    Args:
        rows (torch.Tensor): 形状 (B*h*w, D)．
        shape (tuple[int, int, int, int]): 元の潜在の形状 (B,D,h,w)．
    Returns:
        torch.Tensor: 形状 (B,D,h,w)．
    """
    b, d, h, w = shape
    return rows.reshape(b, h, w, d).permute(0, 3, 1, 2).contiguous()
