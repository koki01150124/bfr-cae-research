"""既存手法(ベクトル量子化)を説明するスライドを作る．

発表スライド(12/03 版)の 401 枚目「既存手法: ベクトル量子化」に入れることを想定した 2 枚である．
1. 既存手法: ベクトル量子化(最近傍のコードベクトルの番号を送る仕組み，式と流れ図)
2. ベクトル量子化と VP-CAE の違い(比較の表)
流れ図は推論時のスライド(build_vpcae_method_slides.py)と同じ形にそろえる．
表記は発表スライドに合わせ，コロンは半角の「: 」，括弧は半角とする．

実行例(python-pptx は pptx-render の仮想環境にある):
    .ai/pptx-render/.venv_render/bin/python programs/slides/build_vq_slides.py
"""

import sys
from pathlib import Path

from pptx import Presentation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_bp_ae_slides import (MSO_ANCHOR, PP_ALIGN, TEMPLATE, W0, X0, Y0, arrow, new_slide, rect,  # noqa: E402
                                remove_template_slides, table, text_box)
from build_vpcae_method_slides import LIGHT, flow  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT_PPTX = ROOT / "slides" / "20261203_vpcae" / "slides_vq_20261203.pptx"


def slide_vq(prs):
    """1 枚目: ベクトル量子化の仕組み．"""
    s = new_slide(prs, "既存手法: ベクトル量子化", notes=(
        "既存手法として，ベクトル量子化があります．"
        "あらかじめ学習したコードブックの中から，特徴量 z に最も近いベクトルを探し，その番号 k だけを送ります．"
        "受信側では，同じコードブックから番号 k のベクトルを取り出し，Decoder に入力します．"
        "送るビット数はコードブックのベクトル数 K の対数で，例えば K が 256 なら 8 ビットです．"
        "深層学習では VQ-VAE が代表例です．"))
    text_box(s, X0, Y0, W0, 500000, ["特徴量$\\mathbf{z}$をコードブックの最も近いベクトルに置き換え，その**番号**を送る"])
    text_box(s, X0 + 1500000, 1350000, 9000000, 650000,
             ["$k^{*}=\\mathrm{arg}\\underset{k}{\\min}\\ \\|\\mathbf{z}-\\mathbf{c}_k\\|_2^2$"],
             size=28, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    text_box(s, X0, 2000000, W0, 450000, [
        ("※ $\\mathbf{c}_k\\in\\mathbb{R}^{D}$: $k$番目のコードベクトル，$K$: コードベクトルの個数，"
         "$k^{*}$: 送る番号", 24)])
    items = [("text", "$\\mathbf{X}$", 450000), ("enc", "e", 800000), ("text", "$\\mathbf{z}$", 450000),
             ("box", "最近傍探索", 1700000), ("text", "$k^{*}$", 500000), ("box", "通信路", 1250000),
             ("box", "$\\mathbf{c}_{k^{*}}$", 1000000), ("dec", "d", 800000), ("text", "$\\hat{\\mathbf{X}}$", 450000)]
    pos = flow(s, 2650000, 900000, items, x_start=X0 + 30000)
    bx, by, bw, bh = pos["最近傍探索"]
    cx_, cy_, cw_, ch_ = pos["$\\mathbf{c}_{k^{*}}$"]
    box_w = 3600000
    x = (bx + bw // 2 + cx_ + cw_ // 2) // 2 - box_w // 2
    y = by + bh + 300000
    rect(s, x, y, box_w, 520000, [("コードブック $\\mathbf{c}_1,\\ldots,\\mathbf{c}_K$", 24)], rounded=False, fill=LIGHT)
    arrow(s, x + box_w // 2, y - 30000, bx + bw // 2, by + bh + 30000)
    arrow(s, x + box_w // 2, y - 30000, cx_ + cw_ // 2, cy_ + ch_ + 30000)
    text_box(s, X0, 4650000, W0, 1700000, [
        "・送信ビット数は$\\log_2 K$ bit(例: $K=256$なら8 bit)",
        "・代表例: VQ-VAE(van den Oord et al., NeurIPS 2017)"], space_after=6)


def slide_vq_vs_vpcae(prs):
    """2 枚目: ベクトル量子化と VP-CAE の違い．"""
    s = new_slide(prs, "ベクトル量子化とVP-CAEの違い", notes=(
        "ベクトル量子化と VP-CAE を比べます．"
        "ベクトル量子化は 1 つのベクトルを選んで番号を送りますが，VP-CAE は複数のパターンの和で近似し，各パターンを使うかどうかのフラグを送ります．"
        "同じ 128 ビットで表すには，ベクトル量子化では 2 の 128 乗個のコードベクトルが必要で現実的ではありませんが，"
        "VP-CAE では 128 個のパターンの組み合わせで 2 の 128 乗通りを表せます．"
        "また，ベクトル量子化では番号が 1 ビット変わると全く別のベクトルになりますが，VP-CAE では 1 つのパターンが増えるか減るかだけです．"))
    text_box(s, X0, Y0, W0, 500000, ["VP-CAEは，ベクトル量子化の符号を**パターンの和の二値フラグ**にしたもの"])
    table(s, X0, 1450000, W0, [
        ["", "ベクトル量子化(VQ-VAE)", "VP-CAE"],
        ["近似", "1個のコードベクトルを選ぶ", "複数のパターンの**和**"],
        ["送るもの", "番号($\\log_2 K$ bit)", "各パターンの有無($\\tilde{D}$ bit)"],
        ["128 bitで表すには", "$2^{128}$個のコードベクトルが必要", "**128個のパターン**で$2^{128}$通り"],
        ["1 bitの誤り", "全く別のベクトルになる", "**1パターンの増減のみ**"],
        ["符号の探索", "最近傍探索(全候補との距離)", "BCD(1ビットずつ反転)"]],
        col_w=[1.8, 3.6, 3.6], size=20, row_h=520000, left_cols=(0, 1, 2))
    text_box(s, X0, 4800000, W0, 1500000, [
        ("・複数のコードブックの和で近似する手法としてAdditive Quantization", 24),
        ("　(Babenko and Lempitsky, CVPR 2014)があり，VP-CAEは係数を0/1に限った形", 24),
        ("※ 赤字はVP-CAEの利点", 20)], space_after=4)


def main():
    """スライドを作って保存する．"""
    prs = Presentation(str(TEMPLATE))
    remove_template_slides(prs)
    slide_vq(prs)
    slide_vq_vs_vpcae(prs)
    prs.save(str(OUT_PPTX))
    print(f"[slides] {OUT_PPTX}({len(prs.slides)} 枚)")


if __name__ == "__main__":
    main()
