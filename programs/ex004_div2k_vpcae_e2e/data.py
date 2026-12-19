"""order_019：データの読み込み（ex003 の data.py をそのまま用いる）．

学習       : DIV2K Train 800 枚（長辺 1536 px 以下に縮小済み）から 128×128 をランダムに切り出す．データ拡張なし．
             1 エポック = 5,000 更新 × batch 32（ex003 の AE の学習と同じ）．
学習中の検証: DIV2K Validation 100 枚から seed 0 で 1 枚 2 個の 128×128 パッチ（計 200 枚，ex003 と同じ）．
特徴量     : DIV2K Train の 0001〜0700 から 1 枚 1 個の 128×128 パッチ（seed 0，ex003 と同じ）．評価時の BCD の許容誤差の基準に用いる．
最終評価   : Kodak24．
画素値は 0〜255 の float32 テンソルで扱う．
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ext import d3  # noqa: E402


def load_dataloader(seed=0, batch_size=32, samples_per_epoch=32 * 5000, num_workers=6):
    """学習用・検証用の DataLoader を作る（ex003 の load_dataloader と同一）．

    Args:
        seed (int): シャッフルと切り出し位置の乱数シード．
        batch_size (int): ミニバッチサイズ．
        samples_per_epoch (int): 1 エポックのパッチ数．
        num_workers (int): 学習用 DataLoader のワーカ数．
    Returns:
        tuple[DataLoader, DataLoader]: 学習用（(x, x)，形状 (B,3,128,128)，0〜255），検証用（200 パッチ）．
    """
    return d3.load_dataloader(seed, batch_size, samples_per_epoch, num_workers)


valid_patches = d3.valid_patches
feature_patches = d3.feature_patches
load_kodak = d3.load_kodak
latent_to_rows = d3.latent_to_rows
rows_to_latent = d3.rows_to_latent
