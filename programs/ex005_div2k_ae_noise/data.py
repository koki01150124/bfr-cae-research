"""order_020：データの読み込み（ex003 の data.py をそのまま用いる）．

学習: DIV2K Train 800 枚から 128×128 をランダムに切り出す．データ拡張なし．1 エポック = 5,000 更新 × batch 32．
検証: DIV2K Validation の固定パッチ 200 枚（ex003 と同じ）．
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.append(str(Path(__file__).resolve().parents[1] / "ex0032_kodak_vpcae_structure"))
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
