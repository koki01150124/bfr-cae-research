"""order_007（200 エポックへの継続学習）の準備：100 エポックまで学習済みの run を新しい実験ディレクトリへ複製する CLI．

元の run（order_006 の ex0013，Train BER = 0.1 は order_005 の ex0012）は読み取りのみとし，一切変更しない．
複製先では train.py の再開機能（last_checkpoint.pth から重み・Adam・ReduceLROnPlateau・乱数状態を復元）により
--epochs 200 で学習を継続する．100 エポック時点の状態は複製先にも以下の名前で別途残し，継続学習で上書きされない．
    checkpoint_epoch100.pth : last_checkpoint.pth の複製（エポック 100 の完全なチェックポイント）
    best_model_ep100.pth    : best_model.pth の複製（エポック 100 までの best）
    log_ep100.json          : log.json の複製（エポック 0〜100）
    config_ep100.json       : config.json の複製
複製は一時ディレクトリに作成してから改名し，最後に seeded_from.json（複製元のパスと SHA-256）を書き込む．
seeded_from.json がある run は複製済みとして内容を照合し，再複製しない（中断後の再実行に対して安全）．

実行例:
    python programs/ex001_div2k_bfr_cae/prepare_continuation.py
"""

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
from pathlib import Path

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import PROJECT_ROOT  # noqa: E402

OUT_005 = PROJECT_ROOT / "outputs" / "ex0012_div2k_bfr_cae_obj_bsc"
OUT_006 = PROJECT_ROOT / "outputs" / "ex0013_div2k_bfr_cae_ber_matched"
OUT_007 = PROJECT_ROOT / "outputs" / "ex0014_div2k_bfr_cae_ep200"
METHODS = ["bfr_cae_fixed_xor", "bfr_cae_fixed_flip_xor"]
TRAIN_BERS = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1]
SEEDS = [0, 1, 2]
SOURCE_EPOCH = 100
# 複製元のファイル名 -> 複製先のファイル名の一覧（同じ元ファイルを継続用と保存用の 2 つの名前で置く）
COPY_MAP = [
    ("config.json", "config.json"), ("config.json", "config_ep100.json"),
    ("log.json", "log.json"), ("log.json", "log_ep100.json"),
    ("best_model.pth", "best_model.pth"), ("best_model.pth", "best_model_ep100.pth"),
    ("last_checkpoint.pth", "last_checkpoint.pth"), ("last_checkpoint.pth", "checkpoint_epoch100.pth"),
]


def sha256(path):
    """ファイルの SHA-256 を返す．

    Args:
        path (Path): ファイルのパス．
    Returns:
        str: 16 進表記のハッシュ値．
    """
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_subdir(method, ber, seed):
    """実験ディレクトリからの相対パス（{手法}/{ハイパーパラメータ}/{seed}）を返す．

    Args:
        method (str): 手法名．
        ber (float): Train BER．
        seed (int): seed．
    Returns:
        Path: 相対パス．
    """
    return Path(method) / f"lc128_lr0.0001_ber{ber:g}_bs32" / str(seed)


def source_dir(method, ber, seed):
    """複製元の run ディレクトリを返す（Train BER = 0.1 は order_005 の run）．"""
    root = OUT_005 if math.isclose(ber, 0.1) else OUT_006
    return root / run_subdir(method, ber, seed)


def check_source(src, epoch=None):
    """複製元が epoch まで正常に学習済みであることを確認する．

    Args:
        src (Path): 複製元の run ディレクトリ．
        epoch (int | None): 期待する学習済みエポック数（None なら SOURCE_EPOCH）．
    Returns:
        None（不備があれば RuntimeError）．
    """
    epoch = SOURCE_EPOCH if epoch is None else epoch
    missing = [name for name, _ in COPY_MAP if not (src / name).exists()]
    if missing:
        raise RuntimeError(f"{src} に {missing} が無い．")
    ckpt_epoch = torch.load(src / "last_checkpoint.pth", map_location="cpu", weights_only=False)["epoch"]
    log_epochs = json.load(open(src / "log.json"))["epoch"]
    if ckpt_epoch != epoch or log_epochs != list(range(epoch + 1)):
        raise RuntimeError(f"{src} は {epoch} エポックで終了した run ではない（checkpoint {ckpt_epoch}）．")


def verify_seeded(src, dst):
    """複製済みの run について，複製元が変更されておらず保存用の複製が元と一致することを確認する．

    Args:
        src (Path): 複製元の run ディレクトリ．
        dst (Path): 複製先の run ディレクトリ．
    Returns:
        dict: seeded_from.json の内容．
    """
    rec = json.load(open(dst / "seeded_from.json"))
    if Path(rec["source_dir"]) != src:
        raise RuntimeError(f"{dst} は別の run（{rec['source_dir']}）から複製されている．")
    for name, digest in rec["source_sha256"].items():
        if sha256(src / name) != digest:
            raise RuntimeError(f"複製元 {src / name} が複製後に変更されている．")
    for src_name, dst_name in COPY_MAP:
        if dst_name.endswith(("_ep100.json", "_ep100.pth", "epoch100.pth")) and \
                sha256(dst / dst_name) != rec["source_sha256"][src_name]:
            raise RuntimeError(f"{dst / dst_name} が 100 エポック時点の内容と一致しない．")
    return rec


def seed_run(src, dst):
    """1 run を複製する（複製済みなら照合のみ）．

    Args:
        src (Path): 複製元の run ディレクトリ．
        dst (Path): 複製先の run ディレクトリ．
    Returns:
        str: "seeded"（今回複製した）または "verified"（複製済みを照合した）．
    """
    if (dst / "seeded_from.json").exists():
        verify_seeded(src, dst)
        return "verified"
    if dst.exists():
        raise RuntimeError(f"{dst} が seeded_from.json なしで存在する（手動で確認すること）．")
    check_source(src)
    tmp = dst.with_name(dst.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)  # 前回の複製が途中で中断した残骸（複製先の一時ディレクトリのみ）
    tmp.mkdir(parents=True)
    digests = {name: sha256(src / name) for name in dict(COPY_MAP)}
    for src_name, dst_name in COPY_MAP:
        shutil.copy2(src / src_name, tmp / dst_name)
        if sha256(tmp / dst_name) != digests[src_name]:
            raise RuntimeError(f"{tmp / dst_name} の複製が元と一致しない．")
    tmp.rename(dst)
    with open(dst / "seeded_from.json", "w") as f:
        json.dump({"source_dir": str(src), "source_epoch": SOURCE_EPOCH, "source_sha256": digests,
                   "copy_map": COPY_MAP}, f, indent=4, ensure_ascii=False)
    return "seeded"


def main(argv=None):
    """全 Train BER x 手法 x seed の run を複製し，結果の一覧を表示する．"""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dest-root", type=str, default=str(OUT_007))
    a = p.parse_args(argv)
    dest_root = Path(a.dest_root)
    counts = {"seeded": 0, "verified": 0}
    for ber in TRAIN_BERS:
        for method in METHODS:
            for seed in SEEDS:
                status = seed_run(source_dir(method, ber, seed), dest_root / run_subdir(method, ber, seed))
                counts[status] += 1
                print(f"[{status}] {method} ber={ber:g} seed={seed}", flush=True)
    print(counts)


if __name__ == "__main__":
    main()
