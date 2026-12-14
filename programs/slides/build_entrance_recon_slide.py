"""大学院入試の発表スライドの「BFR-CAE の問題点」（11 枚目）に使う，復元画像の比較のスライドを作る．

2 枚を出力し，ユーザーがどちらかを選んで自身のスライドに使う．
    1 枚目: 原画像，JPEG，BFR-CAE（128×128 パッチごとの処理．学会のスライドと同じ処理）
    2 枚目: 原画像，JPEG，BFR-CAE（画像全体での処理．10 枚目の PSNR の評価と同じ処理）
図と数値は make_entrance_recon.py と make_entrance_recon_patch.py が slides/entrance/figures/ に作ったものを読み込む．
書式はユーザーのスライドに合わせ，「見出し:」の次の行に字下げした本文を置く（インデント 0 は 28 pt，インデント 1 は 24 pt）．
表記はコロンを半角の「: 」，括弧を半角とする．

実行例（python-pptx は pptx-render の仮想環境にある）:
    .venv_pytorch/bin/python programs/slides/make_entrance_recon.py
    .venv_pytorch/bin/python programs/slides/make_entrance_recon_patch.py
    .ai/pptx-render/.venv_render/bin/python programs/slides/build_entrance_recon_slide.py
"""

import json
import sys
from pathlib import Path

from PIL import Image
from pptx import Presentation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_bp_ae_slides import PP_ALIGN, TEMPLATE, W0, X0, Y0, new_slide, picture, remove_template_slides, text_box  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "slides" / "entrance" / "figures"
OUT_PPTX = ROOT / "slides" / "entrance" / "slide_recon_compare_kodim04.pptx"
INFO = json.load(open(FIG / "recon_kodim04_patch.json"))
JPEG = INFO["jpeg"]


def slide_compare(prs, key, label, col_label, psnr, extra_lines, notes):
    """復元画像の比較のスライドを 1 枚作る（画像を個別に置き，見出しはスライドの文字で付ける）．

    Args:
        prs (Presentation): プレゼンテーション．
        key (str): BFR-CAE の画像の名前（"patch" または "whole"）．
        label (str): BFR-CAE の処理の説明（下の注記に使う）．
        col_label (str): BFR-CAE の列の見出しの 2 行目．
        psnr (float): BFR-CAE の PSNR [dB]．
        extra_lines (list[str]): 課題の箇条書きに加える行．
        notes (str): 発表者ノート．
    """
    s = new_slide(prs, "BFR-CAEの問題点", notes=notes)
    text_box(s, X0, Y0, W0, 600000, ["復元画像に改善の余地がある"], space_after=0)
    cols = [("orig", "原画像", ""), ("jpeg", "JPEG", ""), (key, "BFR-CAE", col_label)]
    cw, gap = 1450000, 80000
    w_px, h_px = Image.open(FIG / "recon_kodim04_box_orig.png").size
    full_h = int(cw * h_px / w_px)
    cw_px, ch_px = Image.open(FIG / "recon_kodim04_confcrop_orig.png").size
    crop_h = int(cw * ch_px / cw_px)
    y_label, y_full = Y0 + 560000, Y0 + 1180000
    for j, (name, head, sub) in enumerate(cols):
        x = X0 + j * (cw + gap)
        lines = [(head, 20)] + ([(sub, 20)] if sub else [])
        text_box(s, x - 350000, y_label + (0 if sub else 300000), cw + 700000, 620000, lines, align=PP_ALIGN.CENTER,
                 space_after=0)
        picture(s, FIG / f"recon_kodim04_box_{name}.png", x, y_full, w=cw, h=full_h)
        picture(s, FIG / f"recon_kodim04_confcrop_{name}.png", x, y_full + full_h + 60000, w=cw, h=crop_h)
    x = X0 + 3 * cw + 2 * gap + 450000
    diff = JPEG["psnr"] - psnr
    text_box(s, x, Y0 + 900000, X0 + W0 - x, 4200000, [
        "同程度のビット数での比較:",
        (f"　JPEG: {JPEG['bpp']:.2f} bpp，{JPEG['psnr']:.2f} dB", 24),
        (f"　BFR-CAE: 2.00 bpp，{psnr:.2f} dB", 24),
        (f"　→ **PSNRが約{diff:.0f} dB低い**", 24),
        ("", 12),
        "課題:",
        ("　帽子の編み目などの細かい模様が失われる", 24),
        *[(f"　{t}", 24) for t in extra_lines]], space_after=6)
    text_box(s, X0, Y0 + 5280000, W0, 300000, [
        (f"kodim04，ビット反転なし，BFR-CAEは{label}．下段は黄枠の拡大．JPEGは2 bpp以下で最大の品質", 16)], space_after=0)


def main():
    """2 枚のスライドを作って保存する．"""
    prs = Presentation(str(TEMPLATE))
    remove_template_slides(prs)
    slide_compare(prs, "patch", "128×128パッチごとに処理", "(128×128パッチ)", INFO["patch"]["psnr"],
                  ["128×128パッチの境目に格子状のノイズ"], notes=(
                      "同じ画像を，JPEG と BFR-CAE で同程度のビット数に圧縮して比べました．ビット反転はありません．"
                      f"JPEG は {JPEG['bpp']:.2f} bpp で {JPEG['psnr']:.1f} dB ですが，BFR-CAE は 2 bpp で {INFO['patch']['psnr']:.1f} dB です．"
                      "下の拡大を見ると，BFR-CAE では帽子の編み目のような細かい模様が失われています．"
                      "また，画像を 128×128 のパッチに分けて処理しているため，パッチの境目に格子状のノイズが見えます．"
                      "このように，BFR-CAE はビット反転には強い一方で，復元画像の品質に改善の余地があります．"))
    slide_compare(prs, "whole", "画像全体を一度に処理", "(画像全体)", INFO["whole"]["psnr"], [], notes=(
        "同じ画像を，JPEG と BFR-CAE で同程度のビット数に圧縮して比べました．ビット反転はありません．"
        f"JPEG は {JPEG['bpp']:.2f} bpp で {JPEG['psnr']:.1f} dB ですが，BFR-CAE は 2 bpp で {INFO['whole']['psnr']:.1f} dB です．"
        "下の拡大を見ると，BFR-CAE では帽子の編み目のような細かい模様が失われ，全体にぼやけています．"
        "このように，BFR-CAE はビット反転には強い一方で，復元画像の品質に改善の余地があります．"))
    prs.save(str(OUT_PPTX))
    print(f"[slides] {OUT_PPTX}({len(prs.slides)} 枚)")


if __name__ == "__main__":
    main()
