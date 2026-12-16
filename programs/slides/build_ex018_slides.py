"""order_018（report_018）のゼミ発表スライドを作る．

内容: VP-CAE（Theis 構造）のパターン数 D̃ を 3072 まで増やし，近似誤差を 0 に近づけると PSNR が AE 単体に近づくかを
確かめた結果と，CAE，JPEG との比較．
対象: 研究室のゼミ（先生と研究室のメンバー）．2026-12-17（木）の発表を想定する．slides_vpcae_theis_20261207（order_016）と
slides_vpcae_ood_20261208（order_017）の続きである．
図と数値は make_ex018_figures.py が outputs/ex0031_kodak_vpcae_theis_large_dt/figures/slides/ に作ったものを読み込む．
表記はコロンを半角の「: 」，括弧を半角とし，noise の訳語は「ノイズ」とする．

実行例（python-pptx は pptx-render の仮想環境にある）:
    .venv_pytorch/bin/python programs/slides/make_ex018_figures.py
    .ai/pptx-render/.venv_render/bin/python programs/slides/build_ex018_slides.py
"""

import json
import sys
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.enum.shapes import PP_PLACEHOLDER
from pptx.util import Pt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_bp_ae_slides import (MSO_ANCHOR, PP_ALIGN, TEMPLATE, W0, X0, Y0, add_slide_number, new_slide,  # noqa: E402
                                picture, remove_template_slides, table, text_box)

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "outputs" / "ex0031_kodak_vpcae_theis_large_dt" / "figures" / "slides"
OUT_PPTX = ROOT / "slides" / "20261217_vpcae_large_dt" / "slides_vpcae_large_dt_20261217.pptx"
AUTHOR = "渡邉光喜"
N = json.load(open(FIG / "numbers.json"))
T = {r["dt"]: r for r in N["table"]}
AE = N["ae_only"]
NOISE = {r["dt"]: r for r in N["noise"]}
MI = {r["dt"]: r for r in N["multi_init"]}
RUNS = {int(k): v for k, v in N["runs"].items()}
REF = N["ref_psnr"]
DT = "$\\tilde{D}$"


def fig_w(path, h):
    """高さ h（EMU）で置いたときの画像の幅（EMU）を返す．"""
    w, hh = Image.open(path).size
    return int(h * w / hh)


def slide_title(prs):
    """表紙．"""
    s = prs.slides.add_slide(prs.slide_layouts[0])
    s.shapes.title.text = "パターン数を大きく増やした\nVP-CAEの近似誤差と画質"
    for p in s.shapes.title.text_frame.paragraphs:
        for r in p.runs:
            r.font.size = Pt(36)
    s.placeholders[1].text = AUTHOR
    for ph in list(s.placeholders):
        if ph.placeholder_format.type in (PP_PLACEHOLDER.DATE, PP_PLACEHOLDER.FOOTER):
            ph._element.getparent().remove(ph._element)
    add_slide_number(s, 1)
    s.notes_slide.notes_text_frame.text = (
        "VP-CAE のパターン数を大きく増やして，近似の誤差を小さくしたときに画質がどうなるかを調べた結果を報告します．")


def slide_background(prs):
    """前回までの結果と課題．"""
    s = new_slide(prs, "前回の結果: VP-CAEはCAEに遠く及ばない", notes=(
        "前回までの結果です．Theis 構造の VP-CAE は，CAE より PSNR で 6.5 から 10.9 dB 低くなりました．"
        "AE 単体では 50 dB あるのに，3 bpp の VP-CAE でも 30.6 dB しかなく，画質の低下のほとんどは Va による近似で生じています．"
        "先生からは，ビット誤りへの強さなどを主張するなら，まず CAE や JPEG と同等の PSNR，SSIM，MS-SSIM が必要だと指摘を受けました．"))
    text_box(s, X0, Y0, W0, 2600000, [
        "前回の結果(Theis構造，Kodak24)",
        "・VP-CAEはCAEよりPSNRで6.5〜10.9 dB低い",
        f"・AE単体{AE['psnr']:.1f} dB → VP-CAE {T[192]['psnr']:.1f} dB (3 bpp)",
        ("　→ **画質の低下の大部分は近似で生じる**", 24)], space_after=8)
    text_box(s, X0, Y0 + 2900000, W0, 2200000, [
        "先生からの指摘",
        "・ビット誤りへの強さなどを主張するには，",
        "　CAEやJPEGと同等のPSNR，SSIM，MS-SSIMが必要"], space_after=8)


def slide_goal(prs):
    """目的と仮説．"""
    s = new_slide(prs, "目的: 近似誤差を0に近づければ画質は戻るか", notes=(
        "VP-CAE は，Encoder の出力 z をパターン V の二値の組み合わせ Va と平均 μ で近似し，a を送ります．"
        "山富先輩から，まず近似の誤差をほぼ 0 にできれば，PSNR は AE 単体の 50 dB くらいになるはずなので，パターンを膨大に増やして確かめてはどうかと助言をもらいました．"
        "そこで，ビットレートは度外視して，パターン数を 3072 まで増やしました．問いは 3 つです．"))
    text_box(s, X0, Y0, W0, 1300000, [
        "VP-CAE: $\\mathbf{z}\\approx\\mathbf{V}\\mathbf{a}+\\boldsymbol{\\mu}$ と近似し，$\\mathbf{a}\\in\\{0,1\\}^{\\tilde{D}}$ を送る",
        ("$\\mathbf{V}$: パターン($96\\times\\tilde{D}$)，$\\boldsymbol{\\mu}$: チャネル平均，ビットレート: $\\tilde{D}/64$ bpp", 22)],
        space_after=6)
    text_box(s, X0, Y0 + 1450000, W0, 1300000, [
        "仮説",
        "・近似誤差をほぼ0にできれば，PSNRはAE単体の約50 dBに近づく",
        "・パターン数$\\tilde{D}$を大きく増やして確かめる(**ビットレートは度外視**)"], space_after=6)
    text_box(s, X0, Y0 + 3200000, W0, 2200000, [
        "調べること",
        "1. $\\tilde{D}$を増やすと近似誤差は0に近づくか",
        "2. 近似誤差が小さくなると，PSNRはAE単体に近づくか",
        "3. 近似誤差が下がらない場合，原因は$\\mathbf{a}$の探索(BCD)か"], space_after=6)


def slide_setup(prs):
    """実験条件．"""
    s = new_slide(prs, "実験条件: パターン数だけを増やす", notes=(
        "実験条件です．AE は前回学習した Theis 構造の seed 0 をそのまま使いました．"
        "パターン数は 384 から 3072 で，ビットレートでは 6 から 48 bpp です．48 bpp は，z を float32 のまま送るのと同じビット数です．"
        "V の学習方法は前回と同じで，D̃ = 192 で実行し直すと前回の結果と完全に一致することを確認しました．"))
    table(s, X0, Y0 + 50000, W0, [
        ["項目", "条件"],
        ["AE", "前回学習したTheis構造(seed 0)．再学習しない"],
        ["パターン数 $\\tilde{D}$", "384，768，1536，3072 (6，12，24，48 bpp)．192以下は前回の結果"],
        ["$\\mathbf{V}$の学習", "前回と同じ(学習特徴量10万本，交互最適化の上限100回)"],
        ["評価", "Kodak24のPSNR，SSIM，MS-SSIM，特徴量の相対誤差"]],
        col_w=[2.4, 7.6], size=20, row_h=560000, left_cols=(0, 1))
    text_box(s, X0, Y0 + 3150000, W0, 2200000, [
        ("・48 bppは，$\\mathbf{z}$(96次元)をfloat32のまま送るのと同じビット数", 22),
        ("・24 bppは，非圧縮の画像(RGB各8ビット)と同じデータ量", 22),
        ("・$\\tilde{D}=192$で実行し直し，前回の結果と完全に一致することを確認", 22)], space_after=8)


def slide_rel_err(prs):
    """近似誤差．"""
    s = new_slide(prs, "近似誤差: 2倍ごとに1/2.6〜1/4", notes=(
        "パターン数と，学習特徴量の近似の相対誤差です．192 以下は前回，384 以上は今回の結果です．"
        f"D̃ を 2 倍にするごとに相対誤差は 1/2.6 から 1/4 になり，3072 では {T[3072]['rel_err']:.5f} までほぼ 0 に近づきました．"
        "検証パッチでも学習特徴量の 1.2 倍程度で，パターンを増やしても過学習が強まる様子はありませんでした．"))
    path = FIG / "fig_rel_err.png"
    h = 4500000
    picture(s, path, X0, Y0 + 50000, h=h)
    x = X0 + fig_w(path, h) + 150000
    text_box(s, x, Y0 + 500000, X0 + W0 - x, 4000000, [
        ("学習特徴量の相対誤差", 20),
        *[(f"・{DT}={d}: {T[d]['rel_err']:.{5 if d > 700 else 4}f}", 22) for d in (192, 384, 768, 1536, 3072)],
        ("", 8),
        ("・2倍ごとに1/2.6〜1/4", 22),
        ("・**誤差はほぼ0に近づく**", 22),
        ("・検証パッチでも約1.2倍(過学習なし)", 20)], space_after=6)


def slide_psnr(prs):
    """画質．"""
    s = new_slide(prs, f"画質: 48 bppでPSNR {T[3072]['psnr']:.1f} dB，AE単体に迫る", notes=(
        f"Kodak24 の PSNR です．パターン数を 2 倍にするごとに 3.5 から 4.9 dB 上がり，3072 で {T[3072]['psnr']:.2f} dB になりました．"
        f"AE 単体の {AE['psnr']:.2f} dB との差は {AE['psnr'] - T[3072]['psnr']:.1f} dB です．SSIM と MS-SSIM も AE 単体に近づきました．"
        "近似の誤差を小さくすれば画質は AE 単体に近づくという仮説は，この範囲では成り立っています．"))
    path = FIG / "fig_psnr.png"
    h = 4500000
    picture(s, path, X0, Y0 + 50000, h=h)
    x = X0 + fig_w(path, h) + 150000
    rows = [[f"{DT}", "bpp", "PSNR", "SSIM", "MS-SSIM"]]
    for d in (192, 384, 768, 1536, 3072):
        r = T[d]
        rows.append([str(d), f"{d // 64}", f"{r['psnr']:.2f}", f"{r['ssim']:.3f}", f"{r['msssim']:.3f}"])
    rows.append(["AE単体", "—", f"{AE['psnr']:.2f}", f"{AE['ssim']:.3f}", f"{AE['msssim']:.4f}"])
    table(s, x, Y0 + 250000, X0 + W0 - x, rows, col_w=[1.2, 0.8, 1.1, 1.1, 1.3], size=16, row_h=400000)
    text_box(s, x, Y0 + 3250000, X0 + W0 - x, 1800000, [
        ("・2倍ごとに3.5〜4.9 dB向上", 22),
        (f"・3072でAE単体との差は**{AE['psnr'] - T[3072]['psnr']:.1f} dB**", 22),
        (f"　(3 bppでは{AE['psnr'] - T[192]['psnr']:.1f} dB)", 20)],
        space_after=6)


def slide_images(prs):
    """復元画像．"""
    s = new_slide(prs, "復元画像: 3072ではAE単体と見分けがつかない", notes=(
        "前回の Figure 5 と同じ 3 枚，同じ位置を拡大しました．192 で見えていた 8×8 画素ごとの色の付いたノイズは，768 でほぼ見えなくなり，"
        "3072 では AE 単体と目視では区別できません．"))
    cols = [("orig", "原画像"), ("dt192", f"{DT}=192\n(3 bpp)"), ("dt768", f"{DT}=768\n(12 bpp)"),
            ("dt3072", f"{DT}=3072\n(48 bpp)"), ("ae", "AE単体")]
    img, gap, x0, y0 = 1180000, 70000, X0 + 250000, Y0
    for j, (_, title) in enumerate(cols):
        text_box(s, x0 + j * (img + gap) - 80000, y0, img + 160000, 560000, [(ln, 16) for ln in title.split("\n")],
                 align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.BOTTOM, space_after=0)
    y = y0 + 580000
    for c in N["crops"]:
        for j, (key, _) in enumerate(cols):
            x = x0 + j * (img + gap)
            picture(s, FIG / f"crop_{c['image']}_{key}.png", x, y, w=img, h=img)
            label = c["image"] if key == "orig" else f"{c[key]:.1f} dB"
            text_box(s, x - 60000, y + img, img + 120000, 260000, [(label, 13)], align=PP_ALIGN.CENTER, space_after=0)
        y += img + 270000
    x = x0 + 5 * (img + gap) + 150000
    text_box(s, x, Y0 + 1300000, X0 + W0 - x, 3000000, [
        ("・192: 8×8画素ごとの色の付いたノイズ", 20),
        ("・768: ノイズはほぼ見えない", 20),
        ("・3072: AE単体と区別できない", 20)], space_after=12)
    text_box(s, X0, Y0 + 5250000, W0, 320000, [("seed 0，128×128画素を拡大．下は画像全体のPSNR", 13)], space_after=0)


def slide_noise(prs):
    """ガウスノイズとの比較．"""
    s = new_slide(prs, "PSNRは誤差の向きではなく大きさで決まる", notes=(
        "近似の誤差と同じ大きさのガウスノイズを z に加えて，Decoder に入れてみました．"
        "D̃ が 192 以上では，VP-CAE とノイズの PSNR の差は 0.14 dB 以下で，ほぼ重なります．"
        "つまり，画質は誤差の向きではなく大きさで決まっていて，前回考えた『Decoder が Va の誤差の向きに弱い』という可能性は否定されました．"
        "D̃ が 96 より小さいときだけノイズの方がよいのは，Va が部分空間に限られることが影響していると考えています．"))
    path = FIG / "fig_noise.png"
    h = 4500000
    picture(s, path, X0, Y0 + 50000, h=h)
    x = X0 + fig_w(path, h) + 150000
    diff = max(abs(NOISE[d]["noise_psnr"] - NOISE[d]["vp_psnr"]) for d in (192, 384, 768, 1536, 3072))
    text_box(s, x, Y0 + 300000, X0 + W0 - x, 4500000, [
        ("$\\mathbf{z}$に近似誤差と同じ大きさのノイズを加える", 20),
        ("", 8),
        (f"・{DT}≥192ではVP-CAEとの差が{diff:.2f} dB以下", 22),
        ("・**画質は誤差の大きさでほぼ決まる**", 22),
        ("・誤差の向きの影響は小さい", 22),
        (f"・{DT}<96だけはノイズの方が高い", 20)], space_after=8)


def slide_multi_init(prs):
    """BCD の初期値の比較．"""
    s = new_slide(prs, "BCDの探索の不足による損失は小さい", notes=(
        "BCD が局所解で止まっている影響を調べるため，初期値を 5 通りに変えて，位置ごとに最もよい符号を選びました．"
        "約 8 割の位置でよりよい符号が見つかりましたが，PSNR の改善は 0.2 から 0.6 dB でした．"
        "パターン数を 2 倍にしたときの 3.5 から 4.9 dB と比べると小さく，探索の改善は主な課題ではないと考えます．"))
    path = FIG / "fig_multi_init.png"
    h = 4300000
    picture(s, path, X0, Y0 + 100000, h=h)
    x = X0 + fig_w(path, h) + 150000
    text_box(s, x, Y0 + 300000, X0 + W0 - x, 4500000, [
        ("$\\mathbf{a}$の初期値を5通りにし，", 20),
        ("位置ごとに最良の符号を採用(検証パッチ)", 20),
        ("", 8),
        ("・約8割の位置でよりよい符号(局所解)", 22),
        ("・PSNRの改善は0.2〜0.6 dB", 22),
        ("・$\\tilde{D}$を2倍にしたとき", 22),
        ("　(3.5〜4.9 dB)より**はるかに小さい**", 22)], space_after=8)


def slide_rd(prs):
    """CAE，JPEG との比較．"""
    s = new_slide(prs, "課題: 同じ画質に，CAEの約6倍のビットが必要", notes=(
        f"CAE，JPEG と同じ図に描きました．CAE の 1 bpp は {REF['CAE (ensemble)@1.0']:.2f} dB で，VP-CAE では 6 bpp の {T[384]['psnr']:.2f} dB とほぼ同じです．"
        f"CAE の 2 bpp の {REF['CAE (ensemble)@2.0']:.2f} dB は，VP-CAE の 12 bpp の {T[768]['psnr']:.2f} dB に相当します．"
        "つまり，誤差を下げれば画質は戻りますが，そのために CAE の約 6 倍のビットを使っています．"
        "これがビットの効率の問題で，今後の課題です．"))
    path = FIG / "fig_rd.png"
    h = 4200000
    picture(s, path, X0, Y0 + 50000, h=h)
    x = X0 + fig_w(path, h) + 150000
    table(s, x, Y0 + 300000, X0 + W0 - x, [
        ["CAE", "VP-CAE"],
        [f"1 bpp: {REF['CAE (ensemble)@1.0']:.2f} dB", f"6 bpp: {T[384]['psnr']:.2f} dB"],
        [f"2 bpp: {REF['CAE (ensemble)@2.0']:.2f} dB", f"12 bpp: {T[768]['psnr']:.2f} dB"]],
        col_w=[1, 1], size=16, row_h=450000)
    text_box(s, x, Y0 + 1900000, X0 + W0 - x, 2500000, [
        ("・誤差を下げれば画質は戻る", 22),
        ("・ただし**ビットの効率**が悪い", 22),
        (f"・JPEG(1 bpp: {REF['JPEG (4:2:0, optimized)@1.0']:.2f} dB)にも", 20),
        ("　6 bpp未満では届かない", 20)], space_after=8)
    text_box(s, X0, Y0 + 4350000, W0, 900000, [
        ("目標: 1 bppで相対誤差0.023，2 bppで0.0064 (今は6 bppと12 bppが必要)", 24)], space_after=0)


def slide_discussion(prs):
    """考察．"""
    s = new_slide(prs, "考察", notes=(
        "考察です．z を float32 で送るのと同じ 48 bpp で AE 単体まで 2.4 dB に迫ったので，Va という表し方自体に，AE の画質に届かない本質的な制約はないと考えます．"
        "画質は誤差の大きさで決まるので，誤差の向きを工夫するより，同じビット数で誤差を小さくすることが課題です．"
        "例えば 768 から 1536 にすると，1 次元あたり 8 ビット増えますが，誤差は約 1/4 にしか下がりません．"
        "理論上は 1 次元あたり 1 ビットで 1/4 にできるので，ビットの使い方に大きな改善の余地があります．"))
    text_box(s, X0, Y0, W0, 5300000, [
        "仮説は成り立つ",
        "・48 bpp($\\mathbf{z}$をfloat32で送るのと同じ)でAE単体まで2.4 dB",
        "・$\\mathbf{V}\\mathbf{a}$という表し方に，本質的な制約はない",
        ("", 10),
        "課題はビットの効率",
        "・画質は誤差の大きさで決まる → 同じビット数で誤差を下げることが課題",
        "・768→1536: 1次元あたり8ビット増やして誤差は約1/4",
        ("　(ガウス分布の理論値では，1次元あたり1ビットで1/4)", 22)], size=26, space_after=8)


def slide_summary(prs):
    """まとめと今後の課題．"""
    s = new_slide(prs, "まとめと今後の課題", notes=(
        "まとめです．パターン数を増やして近似の誤差をほぼ 0 にすると，PSNR は AE 単体に近づきました．"
        "画質は誤差の大きさで決まり，BCD の探索の不足は小さい影響でした．課題は，CAE と同じ画質に約 6 倍のビットが必要なことです．"
        "今後は，z を単純にスカラー量子化した場合との比較で効率の基準を作り，パターンを多く用意して各位置で数個だけ選ぶ方法など，"
        "少ないビットで誤差を下げる方法を試します．"))
    text_box(s, X0, Y0, W0, 2700000, [
        "まとめ",
        f"・{DT}を3072まで増やすと，誤差はほぼ0，PSNRは{T[3072]['psnr']:.1f} dB(AE単体{AE['psnr']:.1f} dB)",
        "・画質は誤差の大きさで決まる．BCDの探索の不足は小さい",
        "・課題: 同じ画質にCAEの約6倍のビットが必要"], size=24, space_after=6)
    text_box(s, X0, Y0 + 2850000, W0, 2500000, [
        "今後の課題: 少ないビットで誤差を下げる",
        "・$\\mathbf{z}$のスカラー量子化との比較 (効率の基準)",
        "・多くのパターンから各位置で少数を選んで番号を送る方法",
        "・多段の近似，潜在の次元$D$を小さくしたAE"], size=24, space_after=6)


def slide_appendix(prs):
    """補足: 時間とメモリ，交互最適化．"""
    s = new_slide(prs, "補足: 学習時間と交互最適化", notes=(
        "補足です．V の学習は 3072 でも 20 分程度で，VRAM は 4 GiB でした．符号化の BCD は 3072 で 1 枚 14 秒かかります．"
        "384 と 1536 は交互最適化の上限の 100 回で終わりましたが，最後の 10 回の目的関数の減少は 0.01% 程度で，影響は小さいと考えます．"))
    rows = [[f"{DT}", "$\\mathbf{V}$の学習", "VRAM", "BCD (1枚)", "反復回数", "末尾10回の減少"]]
    for d in (384, 768, 1536, 3072):
        r = RUNS[d]
        rows.append([str(d), f"{r['time_sec'] / 60:.1f} 分", f"{r['vram_learn_gib']:.1f} GiB", f"{r['bcd_sec']:.1f} 秒",
                     f"{r['iterations']}" + ("(上限)" if r["stop_reason"] == "max_iters" else ""),
                     f"{100 * r['last_rel_decrease']:.3f}%"])
    table(s, X0, Y0 + 100000, W0, rows, col_w=[1, 1.6, 1.3, 1.5, 1.6, 2], size=18, row_h=480000)
    text_box(s, X0, Y0 + 2800000, W0, 2000000, [
        ("・RTX 3090 1枚．本実験の全体で約1時間", 22),
        ("・384と1536は上限の100回で終了したが，目的関数はほぼ停滞", 22)], space_after=8)


def main():
    """スライドを作って保存する．"""
    prs = Presentation(str(TEMPLATE))
    remove_template_slides(prs)
    for f in (slide_title, slide_background, slide_goal, slide_setup, slide_rel_err, slide_psnr, slide_images,
              slide_noise, slide_multi_init, slide_rd, slide_discussion, slide_summary, slide_appendix):
        f(prs)
    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"[slides] {OUT_PPTX}({len(prs.slides)} 枚)")


if __name__ == "__main__":
    main()
