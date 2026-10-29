"""Train / Validation / Test のデータ分割を照合し，マニフェストを保存する CLI．

確認内容:
    - 各セットの枚数とファイル名（DIV2K Train: 0001-0800，Validation: 0801-0900，Kodak: kodim01-24）
    - 各ファイルの SHA-256 と，セット間で内容が重複していないこと
    - 公式 zip（DIV2K_train_HR.zip / DIV2K_valid_HR.zip）が与えられた場合，展開済みファイルが zip 内のファイルとバイト単位で一致すること

実行例:
    python programs/ex001_div2k_bfr_cae/check_data.py --train-zip datasets/download/DIV2K_train_HR.zip \
        --valid-zip datasets/download/DIV2K_valid_HR.zip
"""

import argparse
import hashlib
import json
import os
import sys
import zipfile
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import DIV2K_TRAIN_DIR, DIV2K_VALID_DIR, KODAK_DIR, PROJECT_ROOT  # noqa: E402
from train import EXPERIMENT  # noqa: E402

EXPECTED = {
    "train": [f"{i:04d}.png" for i in range(1, 801)],
    "valid": [f"{i:04d}.png" for i in range(801, 901)],
    "test": [f"kodim{i:02d}.png" for i in range(1, 25)],
}


def sha256_bytes(data):
    """バイト列の SHA-256．

    Args:
        data (bytes): 入力．
    Returns:
        str: 16 進ダイジェスト．
    """
    return hashlib.sha256(data).hexdigest()


def hash_dir(directory, pattern):
    """ディレクトリ内のファイルの SHA-256 を計算する．

    Args:
        directory (Path): 対象ディレクトリ．
        pattern (str): glob パターン．
    Returns:
        dict[str, str]: ファイル名 -> SHA-256（名前順）．
    """
    files = sorted(Path(directory).glob(pattern))
    return {f.name: sha256_bytes(f.read_bytes()) for f in tqdm(files, leave=False, desc=str(directory))}


def compare_with_zip(zip_path, hashes):
    """展開済みファイルのハッシュを公式 zip 内のファイルと比較する．

    Args:
        zip_path (Path): 公式 zip．
        hashes (dict[str, str]): ファイル名 -> SHA-256．
    Returns:
        dict: zip の SHA-256，zip 内の PNG 数，一致数，不一致・欠落のファイル名．
    """
    zip_hashes = {}
    with zipfile.ZipFile(zip_path) as z:
        for name in tqdm([n for n in z.namelist() if n.endswith(".png")], leave=False, desc=zip_path.name):
            zip_hashes[Path(name).name] = sha256_bytes(z.read(name))
    zip_sha = hashlib.sha256()
    with open(zip_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            zip_sha.update(chunk)
    mismatched = sorted(n for n in hashes if n in zip_hashes and hashes[n] != zip_hashes[n])
    return {"zip": str(zip_path), "zip_sha256": zip_sha.hexdigest(), "zip_png_count": len(zip_hashes),
            "matched": sum(hashes.get(n) == h for n, h in zip_hashes.items()),
            "mismatched": mismatched, "missing_locally": sorted(set(zip_hashes) - set(hashes)),
            "extra_locally": sorted(set(hashes) - set(zip_hashes))}


def main(argv=None):
    """マニフェストを outputs/{EXPERIMENT}/data_manifest.json に保存する．"""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--div2k-train-dir", type=str, default=str(DIV2K_TRAIN_DIR))
    p.add_argument("--div2k-valid-dir", type=str, default=str(DIV2K_VALID_DIR))
    p.add_argument("--kodak-dir", type=str, default=str(KODAK_DIR))
    p.add_argument("--train-zip", type=str)
    p.add_argument("--valid-zip", type=str)
    p.add_argument("--out", type=str, default=str(PROJECT_ROOT / "outputs" / EXPERIMENT / "data_manifest.json"))
    a = p.parse_args(argv)

    dirs = {"train": (a.div2k_train_dir, "*.png"), "valid": (a.div2k_valid_dir, "*.png"),
            "test": (a.kodak_dir, "kodim*.png")}
    hashes = {k: hash_dir(d, pat) for k, (d, pat) in dirs.items()}
    manifest = {"sets": {}, "zip_check": {}}
    for k, h in hashes.items():
        manifest["sets"][k] = {"dir": str(Path(dirs[k][0]).resolve()), "count": len(h),
                               "names_match_official": list(h) == EXPECTED[k], "sha256": h}
    content = {k: set(h.values()) for k, h in hashes.items()}
    manifest["content_overlap"] = {f"{a_}-{b_}": len(content[a_] & content[b_])
                                   for a_, b_ in [("train", "valid"), ("train", "test"), ("valid", "test")]}
    manifest["duplicates_within"] = {k: len(h) - len(set(h.values())) for k, h in hashes.items()}
    for k, z in [("train", a.train_zip), ("valid", a.valid_zip)]:
        if z:
            manifest["zip_check"][k] = compare_with_zip(Path(z), hashes[k])

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(manifest, f, indent=4)
    summary = {k: {kk: vv for kk, vv in v.items() if kk != "sha256"} for k, v in manifest["sets"].items()}
    print(json.dumps({"sets": summary, "content_overlap": manifest["content_overlap"],
                      "duplicates_within": manifest["duplicates_within"],
                      "zip_check": {k: {kk: (vv if not isinstance(vv, list) else len(vv)) for kk, vv in v.items()}
                                    for k, v in manifest["zip_check"].items()}}, indent=2, ensure_ascii=False))
    print(f"保存: {out}")


if __name__ == "__main__":
    main()
