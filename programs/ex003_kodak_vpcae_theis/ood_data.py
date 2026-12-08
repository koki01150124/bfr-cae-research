"""order_017：学習していない種類の画像（評価用）を用意する．

作る評価セット（SCID は参照画像の全 40 枚，それ以外は各 24 枚（Kodak24 と同じ枚数）．保存先は datasets/ex003_kodak_vpcae_theis/ood/{名前}/）:
    scid   : 文字・画面．SCID（Ni et al., IEEE TIP 2017）の参照画像 40 枚（1280×720）をそのまま用いる．
             配布元（https://eezkni.github.io/publications/ESIM.html）からの自動取得ができないため，
             datasets/raw/scid/ に手動で置いたものを読み込む（参照画像のみ．ファイル名で歪み画像を除く）．
    synla  : 線画．SYNLA Plus（MIT ライセンス）の Dataset_Color_1024 から seed 0 で 24 枚を選ぶ（256×256）．
             背景に DIV2K（AE の学習データ）とアニメの画像を含む点に注意．
    shapes : 図形（合成）．単色の背景に，単色で塗った多角形，楕円，長方形と黒い線を重ねる（768×512，seed 0）．
    noise  : 乱数画像（合成）．各画素の RGB を 0〜255 の一様乱数で独立に決める（768×512，seed 1）．
各セットに manifest.json（出所，取得日，利用条件，ファイル名，SHA-256）を保存する．

実行例:
    .venv_pytorch/bin/python programs/ex003_kodak_vpcae_theis/ood_data.py
"""

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PROJECT_ROOT  # noqa: E402

RAW = PROJECT_ROOT / "datasets" / "raw"
OUT = PROJECT_ROOT / "datasets" / "ex003_kodak_vpcae_theis" / "ood"
N_IMAGES = 24
SIZE = (768, 512)  # (幅, 高さ)．Kodak24 の横長の画像と同じ
SOURCES = {
    "scid": {"source": "SCID reference images, https://eezkni.github.io/publications/ESIM.html (OneDrive link)",
             "terms": "\"We have decided to make the data set available to the research community free of charge. "
                      "[...] If you use these images in your research, we kindly ask that you reference this website "
                      "and our paper listed below.\" (Ni et al., ESIM, IEEE TIP 2017)",
             "acquired": "2026-12-08, downloaded manually in a browser (OneDrive refused automated download); "
                         "only ReferenceSCIs/*.bmp were copied to datasets/raw/scid/",
             "sha256_zip": "343754f077e2b4bae9849ca9926b53db08a3418e811989980bbd52d437f71a8b"},
    "synla": {"source": "SYNLA Plus v1.0 Dataset_Color_1024.tar, https://github.com/bloc97/SYNLA-Plus/releases",
              "terms": "MIT License (backgrounds include DIV2K and anime images; README claims fair use for research)",
              "sha256_tar": "5b65e1ad7e81e0bda681d6e5de5734577d6f28a995bbcf35f05ebf1c2e9411b7"},
    "shapes": {"source": "synthetic (this script, seed 0)", "terms": "generated"},
    "noise": {"source": "synthetic (this script, seed 1)", "terms": "generated"},
}


def sha256(path):
    """ファイルの SHA-256 を返す．

    Args:
        path (Path): ファイル．
    Returns:
        str: 16 進の SHA-256．
    """
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def random_color(rng):
    """一様乱数の RGB を返す．

    Args:
        rng (np.random.Generator): 乱数．
    Returns:
        tuple[int, int, int]: RGB．
    """
    return tuple(int(v) for v in rng.integers(0, 256, 3))


def make_shapes(rng):
    """図形の画像を 1 枚作る．

    Args:
        rng (np.random.Generator): 乱数．
    Returns:
        PIL.Image.Image: RGB 画像（SIZE）．
    """
    w, h = SIZE
    img = Image.new("RGB", SIZE, random_color(rng))
    d = ImageDraw.Draw(img)
    for _ in range(int(rng.integers(15, 30))):
        kind = rng.integers(0, 3)
        x0, y0 = int(rng.integers(-50, w)), int(rng.integers(-50, h))
        x1, y1 = x0 + int(rng.integers(30, 300)), y0 + int(rng.integers(30, 300))
        outline, width = ((0, 0, 0), int(rng.integers(1, 5))) if rng.random() < 0.7 else (None, 0)
        if kind == 0:
            d.rectangle([x0, y0, x1, y1], fill=random_color(rng), outline=outline, width=width)
        elif kind == 1:
            d.ellipse([x0, y0, x1, y1], fill=random_color(rng), outline=outline, width=width)
        else:
            pts = [(int(rng.integers(x0, x1)), int(rng.integers(y0, y1))) for _ in range(int(rng.integers(3, 7)))]
            d.polygon(pts, fill=random_color(rng), outline=outline, width=max(width, 1))
    for _ in range(int(rng.integers(5, 15))):  # 黒い線
        pts = [(int(rng.integers(0, w)), int(rng.integers(0, h))) for _ in range(2)]
        d.line(pts, fill=(0, 0, 0), width=int(rng.integers(1, 6)))
    return img


def make_noise(rng):
    """一様乱数の画像（乱数画像）を 1 枚作る．

    Args:
        rng (np.random.Generator): 乱数．
    Returns:
        PIL.Image.Image: RGB 画像（SIZE）．
    """
    return Image.fromarray(rng.integers(0, 256, (SIZE[1], SIZE[0], 3), dtype=np.uint8))


def write_set(name, images):
    """評価セットを保存し，manifest.json を書く．

    Args:
        name (str): セット名．
        images (list[tuple[str, PIL.Image.Image]]): (画像名, 画像)．
    Returns:
        None
    """
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for fname, img in images:
        path = out / f"{fname}.png"
        img.convert("RGB").save(path)
        files.append({"name": fname, "size": list(img.size), "sha256": sha256(path)})
    json.dump({**SOURCES[name], "n": len(files), "files": files}, open(out / "manifest.json", "w"), indent=1)
    print(f"[{name}] {len(files)} 枚 -> {out}")


def main():
    """全ての評価セットを作る（SCID は手動で置かれている場合のみ）．"""
    rng = np.random.default_rng(0)
    write_set("shapes", [(f"shapes{i + 1:02d}", make_shapes(rng)) for i in range(N_IMAGES)])
    rng = np.random.default_rng(1)
    write_set("noise", [(f"noise{i + 1:02d}", make_noise(rng)) for i in range(N_IMAGES)])
    synla = sorted((RAW / "synla_plus" / "Dataset_1024").glob("*.png"))
    pick = np.random.default_rng(0).choice(len(synla), N_IMAGES, replace=False)
    write_set("synla", [(f"synla_{synla[i].stem[:8]}", Image.open(synla[i])) for i in sorted(pick)])
    scid = sorted(p for p in (RAW / "scid").rglob("*") if p.suffix.lower() in (".bmp", ".png")
                  and p.stem.upper().startswith("SCI") and "_" not in p.stem) if (RAW / "scid").exists() else []
    if scid:
        write_set("scid", [(p.stem, Image.open(p)) for p in scid])
    else:
        print("[scid] datasets/raw/scid/ に参照画像がないため，作成しなかった")


if __name__ == "__main__":
    main()
