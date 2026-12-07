"""order_016：データの読み込み（再現実装 theis-cae の data.py を読み取り専用で再利用）．

データの役割（再現 CAE と同じ）:
    学習       : DIV2K Train 800 枚（長辺 1536 px 以下に Lanczos で縮小，theis-cae で作成済み）から
                 128×128 をランダムに切り出す．データ拡張なし．1 エポック = 5,000 更新 × batch 32．
    学習中の検証: DIV2K Validation 100 枚から seed 固定で 1 枚 2 個の 128×128 パッチ（計 200 枚）．
    特徴量     : DIV2K Train の 0001〜0700（index 0〜699）から 1 枚 1 個の 128×128 パッチ（seed 0）．
    最終評価   : Kodak24（評価だけに用いる）．DIV2K Validation の画像全体でも指標を記録する．
画素値は 0〜255 の float32 テンソル (3,H,W) で扱う．
"""

import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import theis  # noqa: E402

PATCH = 128
FEATURE_TRAIN_RANGE = (0, 700)  # DIV2K Train の 0001〜0700
VAL_SEED = 0                    # 検証パッチの切り出し位置（再現 CAE は seed 0 の位置で検証した）


def _td():
    """再現実装の data モジュールを返す．

    Returns:
        module: theis-cae の data.py．
    """
    return theis("data")


def load_dataloader(seed=0, batch_size=32, samples_per_epoch=32 * 5000, num_workers=6):
    """学習用・検証用の DataLoader を作る（再現実装の load_dataloader と同一）．

    検証パッチの位置は再現 CAE と同じにするため，seed によらず VAL_SEED で固定する．

    Args:
        seed (int): シャッフルと切り出し位置の乱数シード．
        batch_size (int): ミニバッチサイズ．
        samples_per_epoch (int): 1 エポックのパッチ数．
        num_workers (int): 学習用 DataLoader のワーカ数．
    Returns:
        tuple[DataLoader, DataLoader]: 学習用（(x, x)，形状 (B,3,128,128)，0〜255），検証用（200 パッチ）．
    """
    td = _td()
    train_loader, _ = td.load_dataloader(seed, batch_size, samples_per_epoch, num_workers)
    # 再現実装のモジュールは別名で読み込んでいるため，ワーカは fork で起動して親のモジュールを引き継ぐ
    # （spawn や forkserver では別名のモジュールをワーカで import できない）
    if num_workers > 0:
        train_loader.multiprocessing_context = "fork"
    val_loader = torch.utils.data.DataLoader(td.FixedPatchDataset("valid", seed=VAL_SEED), batch_size=batch_size,
                                             shuffle=False, num_workers=2, multiprocessing_context="fork")
    return train_loader, val_loader


def valid_patches():
    """学習中の検証と同じ 200 パッチを 1 つのテンソルで返す．

    Returns:
        torch.Tensor: 形状 (200,3,128,128)，値域 0〜255．
    """
    ds = _td().FixedPatchDataset("valid", seed=VAL_SEED)
    return torch.stack([ds[i][0] for i in range(len(ds))])


def feature_patches(seed=0, image_range=FEATURE_TRAIN_RANGE):
    """特徴量の抽出に用いる学習画像のパッチを切り出す（1 枚 1 個，位置は seed の一様乱数）．

    Args:
        seed (int): 切り出し位置の乱数シード．
        image_range (tuple[int, int]): 用いる画像の添字の範囲（ファイル名順）．
    Returns:
        tuple[torch.Tensor, list[dict]]: パッチ (P,3,128,128)（0〜255），出所（画像名と位置）．
    """
    images = _td().PackedImages("train")
    rng = np.random.default_rng(seed)
    patches, sources = [], []
    for i in range(*image_range):
        img, e = images.image(i), images.index[i]
        top, left = int(rng.integers(0, e["h"] - PATCH + 1)), int(rng.integers(0, e["w"] - PATCH + 1))
        patches.append(torch.from_numpy(np.ascontiguousarray(img[top:top + PATCH, left:left + PATCH])).permute(2, 0, 1))
        sources.append({"image": e["name"], "top": top, "left": left})
    return torch.stack(patches).float(), sources


def load_kodak():
    """Kodak24 を読み込む．

    Returns:
        list[tuple[str, np.ndarray]]: (画像名, 形状 (H,W,3) の uint8 配列)．
    """
    return _td().load_kodak()


def load_valid_images():
    """DIV2K Validation 100 枚（長辺 1536 px 以下に縮小済み）を読み込む．

    Returns:
        list[tuple[str, np.ndarray]]: (画像名, 形状 (H,W,3) の uint8 配列)．
    """
    images = _td().PackedImages("valid")
    return [(images.index[i]["name"].replace(".png", ""), np.array(images.image(i))) for i in range(len(images))]


def to_tensor(img):
    """uint8 画像をテンソルに変換し，右端と下端を 8 の倍数まで反射パディングする．

    Args:
        img (np.ndarray): 形状 (H,W,3) の uint8．
    Returns:
        tuple[torch.Tensor, tuple[int, int]]: 形状 (1,3,H',W')（0〜255），元の大きさ (H,W)．
    """
    h, w = img.shape[:2]
    x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)[None].float()
    ph, pw = (-h) % 8, (-w) % 8
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="reflect")
    return x, (h, w)


def latent_to_rows(z):
    """潜在を空間位置ごとの特徴量の行列にする．

    Args:
        z (torch.Tensor): 形状 (B,D,h,w)．
    Returns:
        torch.Tensor: 形状 (B*h*w, D)．行の順序は (b, y, x)．
    """
    b, d, h, w = z.shape
    return z.permute(0, 2, 3, 1).reshape(b * h * w, d)


def rows_to_latent(rows, shape):
    """latent_to_rows の逆変換．

    Args:
        rows (torch.Tensor): 形状 (B*h*w, D)．
        shape (tuple[int, int, int, int]): (B,D,h,w)．
    Returns:
        torch.Tensor: 形状 (B,D,h,w)．
    """
    b, d, h, w = shape
    return rows.reshape(b, h, w, d).permute(0, 3, 1, 2).contiguous()
