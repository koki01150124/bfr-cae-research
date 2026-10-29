"""DIV2K / Kodak / 合成画像のデータセットとデータローダ．

データの役割（order_002 以降のプロトコル "div2k_official_val"）:
    Train      : DIV2K 公式 Train HR（0001-0800.png，800 枚）
    Validation : DIV2K 公式 Validation HR（0801-0900.png，100 枚）．検証損失，ReduceLROnPlateau，best の選択に用いる．
    Test       : Kodak（kodim01-24.png，24 枚）．evaluate.py からのみ読み込み，学習経路（load_dataloader）では使わない．

前処理:
    Train      : 1 画像あたり 1 エポックに 1 枚，RandomCrop(patch) -> 左右反転(0.5) -> 上下反転(0.5) -> [0,1] 化
                 （参照実装 ../autoencoder の src/datasets.py と同一）
    Validation : 画像中央を一辺が 8 の倍数となる最大サイズ（val_crop 指定時は val_crop x val_crop）に切り出し [0,1] 化．
    Test       : 画像全体（768x512 または 512x768）を [0,1] 化．バッチサイズ 1．

公式データの取得と配置:
    https://data.vision.ee.ethz.ch/cvl/DIV2K/ から DIV2K_train_HR.zip と DIV2K_valid_HR.zip を取得し，
    datasets/raw/DIV2K_train_HR/0001.png ... 0800.png，datasets/raw/DIV2K_valid_HR/0801.png ... 0900.png となるよう展開する．
    パスは CLI の --div2k-train-dir / --div2k-valid-dir で変更できる．
"""

import os
import sys
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".ai", "ai-dev-kit", "src"))
from machine_learning_utils import set_seed  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DIV2K_TRAIN_DIR = PROJECT_ROOT / "datasets" / "raw" / "DIV2K_train_HR"
DIV2K_VALID_DIR = PROJECT_ROOT / "datasets" / "raw" / "DIV2K_valid_HR"
KODAK_DIR = PROJECT_ROOT / "datasets" / "raw" / "kodak"
OFFICIAL_COUNTS = {"train": 800, "valid": 100}
OFFICIAL_URL = "https://data.vision.ee.ethz.ch/cvl/DIV2K/"


class ImageFiles(Dataset):
    """画像ファイルのリストに変換を適用して返すデータセット．"""

    def __init__(self, files, transform):
        """
        Args:
            files (list[Path]): 画像ファイルのパス．
            transform (Callable): PIL 画像 -> torch.Tensor (3, H, W) の変換．
        """
        self.files = list(files)
        self.transform = transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        """
        Args:
            idx (int): インデックス．
        Returns:
            torch.Tensor: 画像．形状 (3, H, W)，値域 [0,1]．
        """
        return self.transform(Image.open(self.files[idx]).convert("RGB"))


class SyntheticImages(Dataset):
    """実データを用いない検証用の合成画像（滑らかなグラデーション + ガウス状の斑点）．"""

    def __init__(self, num_images, size, seed=0):
        """
        Args:
            num_images (int): 画像枚数．
            size (int): 画像の一辺（8 の倍数）．
            seed (int): 画像生成の乱数シード．
        """
        rng = np.random.default_rng(seed)
        yy, xx = np.meshgrid(np.linspace(0, 1, size), np.linspace(0, 1, size), indexing="ij")
        images = []
        for _ in range(num_images):
            a = rng.uniform(-1, 1, size=(3, 3))
            img = 0.5 + 0.25 * (a[:, 0:1, None] * xx + a[:, 1:2, None] * yy + a[:, 2:3, None] * xx * yy)
            for _ in range(4):
                cy, cx, s = rng.uniform(0, 1), rng.uniform(0, 1), rng.uniform(0.05, 0.2)
                blob = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * s ** 2))
                img = img + rng.uniform(-0.4, 0.4, size=(3, 1, 1)) * blob
            images.append(np.clip(img, 0.0, 1.0))
        self.images = torch.tensor(np.stack(images), dtype=torch.float32)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        """
        Args:
            idx (int): インデックス．
        Returns:
            torch.Tensor: 画像．形状 (3, size, size)．
        """
        return self.images[idx]


def div2k_train_transform(patch_size):
    """DIV2K 学習用の前処理（参照実装と同一）．

    Args:
        patch_size (int): 切り出すパッチの一辺．
    Returns:
        T.Compose: PIL 画像 -> torch.Tensor (3, patch, patch)．
    """
    return T.Compose([T.RandomCrop(patch_size), T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.ToTensor()])


def list_kodak(kodak_dir=KODAK_DIR, limit=None):
    """Kodak 画像のファイル一覧を返す．

    Args:
        kodak_dir (str | Path): kodim*.png を含むディレクトリ．
        limit (int | None): 先頭から使用する枚数．
    Returns:
        list[Path]: ファイルパス（名前順）．
    """
    files = sorted(Path(kodak_dir).glob("kodim*.png"))
    if not files:
        raise FileNotFoundError(f"Kodak 画像が見つからない: {kodak_dir}")
    return files[:limit]


def kodak_dataset(kodak_dir=KODAK_DIR, limit=None):
    """Kodak 評価用データセット（画像全体，前処理は [0,1] 化のみ）．

    Args:
        kodak_dir (str | Path): Kodak ディレクトリ．
        limit (int | None): 先頭から使用する枚数．
    Returns:
        ImageFiles: 各要素は形状 (3, H, W) の画像．
    """
    return ImageFiles(list_kodak(kodak_dir, limit), T.ToTensor())


class CenterCropMultiple:
    """画像中央を一辺が multiple の倍数となる最大サイズに切り出す変換．"""

    def __init__(self, multiple=8):
        """
        Args:
            multiple (int): 切り出し後の高さ・幅が満たすべき倍数．
        """
        self.multiple = multiple

    def __call__(self, img):
        """
        Args:
            img (PIL.Image.Image): 入力画像（幅 W，高さ H）．
        Returns:
            PIL.Image.Image: 高さ H - H mod multiple，幅 W - W mod multiple の中央切り出し．
        """
        w, h = img.size
        return TF.center_crop(img, [h - h % self.multiple, w - w % self.multiple])


def div2k_valid_transform(val_crop=None):
    """DIV2K Validation の決定論的な前処理．

    Args:
        val_crop (int | None): None なら 8 の倍数となる最大の中央切り出し，整数なら val_crop x val_crop の中央切り出し．
    Returns:
        T.Compose: PIL 画像 -> torch.Tensor (3, H', W')．
    """
    crop = CenterCropMultiple(8) if val_crop is None else T.CenterCrop(val_crop)
    return T.Compose([crop, T.ToTensor()])


def list_div2k(directory, split, limit=None):
    """DIV2K の画像ファイル一覧を返す．未配置・枚数不一致の場合は取得手順を示して例外を送出する．

    Args:
        directory (str | Path): *.png を含むディレクトリ．
        split (str): "train" または "valid"（期待枚数の確認に用いる）．
        limit (int | None): 先頭から使用する枚数．None なら公式の全枚数を要求する．
    Returns:
        list[Path]: ファイルパス（名前順）．
    """
    files = sorted(Path(directory).glob("*.png"))
    name = f"DIV2K_{split}_HR"
    if not files:
        raise FileNotFoundError(
            f"{name} が見つからない: {directory}\n"
            f"{OFFICIAL_URL}{name}.zip を取得し，{directory}/*.png となるよう展開すること．")
    if limit is None and len(files) != OFFICIAL_COUNTS[split]:
        raise ValueError(f"{name} の枚数が公式（{OFFICIAL_COUNTS[split]} 枚）と異なる: {len(files)} 枚（{directory}）")
    return files[:limit]


def _div2k_datasets(cfg):
    """DIV2K 公式 Train / Validation のデータセットを構築する（Kodak は読み込まない）．

    Args:
        cfg (dict): div2k_train_dir, div2k_valid_dir, patch_size, train_limit, val_limit, val_crop．
    Returns:
        tuple[Dataset, Dataset]: 学習用，検証用．
    """
    train_files = list_div2k(cfg.get("div2k_train_dir") or DIV2K_TRAIN_DIR, "train", cfg.get("train_limit"))
    valid_files = list_div2k(cfg.get("div2k_valid_dir") or DIV2K_VALID_DIR, "valid", cfg.get("val_limit"))
    return (ImageFiles(train_files, div2k_train_transform(cfg["patch_size"])),
            ImageFiles(valid_files, div2k_valid_transform(cfg.get("val_crop"))))


def build_datasets(cfg, seed=0):
    """設定に応じて学習・検証データセットを構築する．

    Args:
        cfg (dict): data_source ("div2k" | "synthetic") とその設定．
        seed (int): 乱数シード（合成画像の生成に用いる）．
    Returns:
        tuple[Dataset, Dataset]: 学習用，検証用．
    """
    if cfg["data_source"] == "synthetic":
        return (SyntheticImages(cfg.get("train_limit") or 32, cfg["patch_size"], seed),
                SyntheticImages(cfg.get("val_limit") or 4, 2 * cfg["patch_size"], seed + 10_000))
    if cfg["data_source"] == "div2k":
        return _div2k_datasets(cfg)
    raise ValueError(f"未知の data_source: {cfg['data_source']}")


def load_dataloader(seed=0, batch_size=32, cfg=None):
    """学習・検証用データローダを構築する（Test 用の Kodak は含まない）．

    Args:
        seed (int): シャッフル・データ拡張の乱数シード．
        batch_size (int): 学習時のミニバッチサイズ．検証は画像サイズが異なりうるため 1．
        cfg (dict): データ設定（build_datasets を参照）．num_workers を含む．
    Returns:
        tuple[DataLoader, DataLoader]: train_dataloader, test_dataloader．
            各バッチは形状 (B, 3, H, W) の画像テンソル（教師信号は入力自身）．
    """
    set_seed(seed)
    train_set, val_set = build_datasets(cfg, seed)
    num_workers = cfg.get("num_workers", 0)
    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers,
        pin_memory=torch.cuda.is_available(), generator=torch.Generator().manual_seed(seed),
        persistent_workers=num_workers > 0,
    )
    val_loader = DataLoader(val_set, batch_size=1, shuffle=False, num_workers=min(num_workers, 4))
    return train_loader, val_loader
