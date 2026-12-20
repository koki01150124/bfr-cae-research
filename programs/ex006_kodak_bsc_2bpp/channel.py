"""order_021：2 元対称通信路（BSC）の反転マスクの生成と，バイト列のビットの反転．

反転マスクは (mask_seed, BER, 画像の番号) から決まる NumPy の乱数で作る．
    - 固定長の手法（VP-CAE，二値 CAE，BFR-CAE）：形状 (128, h, w) のマスク．同じ (mask_seed, BER, 画像) なら 3 手法で同一
    - 可変長の手法（CAE，JPEG）：反転してよい範囲のビット数 n の長さのマスク（同じ乱数の系列から生成）
"""

import numpy as np

BERS = [0.0, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.05, 0.1]
LOW_BER = 1e-4          # この BER 以下は mask_seed を多くする
N_SEEDS_LOW = 20        # BER ≤ 1e-4 の mask_seed の数
N_SEEDS_HIGH = 5        # BER > 1e-4 の mask_seed の数


def mask_seeds(ber):
    """BER ごとの mask_seed の一覧を返す．

    Args:
        ber (float): ビット反転確率．
    Returns:
        list[int]: mask_seed の一覧（BER 0 では [0] のみ）．
    """
    if ber == 0:
        return [0]
    return list(range(N_SEEDS_LOW if ber <= LOW_BER else N_SEEDS_HIGH))


def runs():
    """評価する (BER, mask_seed) の組を全て返す．

    Returns:
        list[tuple[float, int]]: (BER, mask_seed) のリスト．
    """
    return [(ber, s) for ber in BERS for s in mask_seeds(ber)]


def _rng(ber, mask_seed, image_index):
    """(mask_seed, BER, 画像の番号) で決まる乱数生成器．

    Args:
        ber (float): ビット反転確率．
        mask_seed (int): マスクの seed．
        image_index (int): Kodak の画像の番号（0〜23）．
    Returns:
        np.random.Generator: 乱数生成器．
    """
    return np.random.default_rng([mask_seed, int(round(ber * 1e7)), image_index])


def fixed_mask(shape, ber, mask_seed, image_index):
    """固定長の手法の反転マスク．

    Args:
        shape (tuple[int, int, int]): (128, h, w)．
        ber (float): ビット反転確率．
        mask_seed (int): マスクの seed．
        image_index (int): 画像の番号．
    Returns:
        np.ndarray: bool (128, h, w)．True が反転するビット．
    """
    if ber == 0:
        return np.zeros(shape, dtype=bool)
    return _rng(ber, mask_seed, image_index).random(shape) < ber


def stream_mask(n_bits, ber, mask_seed, image_index):
    """可変長の手法の反転マスク（反転してよい範囲のビット列に対する）．

    Args:
        n_bits (int): 反転してよい範囲のビット数．
        ber (float): ビット反転確率．
        mask_seed (int): マスクの seed．
        image_index (int): 画像の番号．
    Returns:
        np.ndarray: bool (n_bits,)．
    """
    if ber == 0:
        return np.zeros(n_bits, dtype=bool)
    return _rng(ber, mask_seed, image_index).random(n_bits) < ber


def flip_bytes(data, start, end, mask):
    """バイト列の [start, end) の範囲のビットを，マスクに従って反転する（ビットはバイトの上位から数える）．

    Args:
        data (bytes): 元のバイト列．
        start (int): 反転してよい範囲の先頭のバイト位置．
        end (int): 範囲の末尾（含まない）のバイト位置．
        mask (np.ndarray): bool ((end - start) * 8,)．
    Returns:
        bytes: 反転後のバイト列．
    """
    seg = np.frombuffer(data[start:end], dtype=np.uint8)
    flipped = seg ^ np.packbits(mask)
    return data[:start] + flipped.tobytes() + data[end:]
