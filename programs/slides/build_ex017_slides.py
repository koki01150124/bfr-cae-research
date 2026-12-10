"""order_017（report_017）のゼミ発表スライドを作る．

内容: DIV2K（写真）で学習した AE（3 層構造，Theis 構造）と VP-CAE を，学習していない種類の画像
（文字・画面，図形，線画，乱数画像）で評価した結果．
対象: 研究室のゼミ（先生と研究室のメンバー）．slides_vpcae_theis_20261207（order_016）の続きとして発表することを想定する．
図と数値は make_ex017_figures.py が outputs/ex003_kodak_vpcae_theis/ood/figures/slides/ に作ったものを読み込む．
表記はコロンを半角の「: 」，括弧を半角とし，noise の訳語は「ノイズ」，一様乱数の評価画像は「乱数画像」とする．

実行例（python-pptx は pptx-render の仮想環境にある）:
    .venv_pytorch/bin/python programs/slides/make_ex017_figures.py
    .ai/pptx-render/.venv_render/bin/python programs/slides/build_ex017_slides.py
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
FIG = ROOT / "outputs" / "ex003_kodak_vpcae_theis" / "ood" / "figures" / "slides"
OUT_PPTX = ROOT / "slides" / "20261208_vpcae_ood" / "slides_vpcae_ood_20261208.pptx"
AUTHOR = "渡邉光喜"
N = json.load(open(FIG / "numbers.json"))
S = {(r["set"], r["arch"], r["condition"]): r for r in N["summary"]}
SET_NAME = {"kodak": "Kodak24", "scid": "文字・画面", "shapes": "図形", "synla": "線画", "noise": "乱数画像"}
OOD = ["scid", "shapes", "synla"]


def v(s, arch, cond, metric="psnr"):
    """要約の値（3 seed の平均）を返す．

    Args:
        s (str): セット．
        arch (str): "3layer" または "theis"．
        cond (str): "ae_only"，"Dt32"，"Dt64"，"Dt128"．
        metric (str): "psnr"，"ssim"，"msssim"，"rel_err"．
    Returns:
        float: 値．
    """
    return S[(s, arch, cond)][f"{metric}_mean"]


def drop(s, arch, cond):
    """Kodak24 と比べた PSNR の低下 [dB]（正の値）．"""
    return v("kodak", arch, cond) - v(s, arch, cond)


def slide_title(prs):
    """表紙．"""
    s = prs.slides.add_slide(prs.slide_layouts[0])
    s.shapes.title.text = "学習していない種類の画像に対する\nAEとVP-CAEの評価"
    for p in s.shapes.title.text_frame.paragraphs:
        for r in p.runs:
            r.font.size = Pt(36)
    s.placeholders[1].text = AUTHOR
    for ph in list(s.placeholders):
        if ph.placeholder_format.type in (PP_PLACEHOLDER.DATE, PP_PLACEHOLDER.FOOTER):
            ph._element.getparent().remove(ph._element)
    add_slide_number(s, 1)
    s.notes_slide.notes_text_frame.text = (
        "前回の Theis 構造との比較の続きです．写真で学習した AE と VP-CAE が，学習していない種類の画像にも対応できるかを調べました．")


def slide_goal(prs):
    """目的．"""
    s = new_slide(prs, "目的: 写真以外の画像にも対応できるか", notes=(
        "前回の AE と V は，DIV2K の写真だけで学習しています．評価に使った Kodak24 も写真です．"
        "実際には，文字の画面やイラストのような写真以外の画像も圧縮したい場面があります．"
        "そこで，学習していない種類の画像で，AE 単体と VP-CAE がどれだけ対応できるかを調べました．追加の学習はしていません．"))
    text_box(s, X0, Y0, W0, 2000000, [
        "・前回のAEと$\\mathbf{V}$は，DIV2K(写真)だけで学習",
        "・評価のKodak24も写真 → 写真以外での性能は未確認"], space_after=10)
    text_box(s, X0, 2700000, W0, 3000000, [
        "目的",
        "・学習していない種類の画像(文字・画面，図形，線画)で，AE単体とVP-CAEの画質を調べる",
        "・3層構造とTheis構造の差が，画像の種類で変わるかを調べる",
        ("※ 追加の学習はせず，前回学習したAE(各3 seed)と$\\mathbf{V}$をそのまま使用", 20)], space_after=10)


def slide_sets(prs):
    """評価セット．"""
    s = new_slide(prs, "評価セット: 写真と，種類の違う4つの画像", notes=(
        "評価に使った 5 つのセットです．Kodak24 が基準の写真です．"
        "文字・画面は，画面の画質評価で使われる SCID の参照画像 40 枚です．図形と乱数画像はプログラムで合成し，線画は MIT ライセンスの SYNLA Plus から選びました．"
        "線画の背景には，AE の学習に使った DIV2K の画像が含まれている可能性がある点に注意してください．"))
    sets = ["kodak", "scid", "shapes", "synla", "noise"]
    gap = 80000
    cw = (W0 - gap * 4) // 5
    for j, key in enumerate(sets):
        x = X0 + j * (cw + gap)
        w, h = Image.open(FIG / f"thumb_{key}.png").size
        ih = min(int(cw * h / w), 1500000)
        iw = int(ih * w / h)
        picture(s, FIG / f"thumb_{key}.png", x + (cw - iw) // 2, Y0 + (1500000 - ih) // 2, w=iw, h=ih)
        text_box(s, x, Y0 + 1520000, cw, 350000, [(SET_NAME[key], 18)], align=PP_ALIGN.CENTER, space_after=0)
    table(s, X0, Y0 + 1950000, W0, [
        ["セット", "内容", "枚数，大きさ", "出所"],
        ["Kodak24", "写真(基準)", "24枚，768×512", "前回と同じ"],
        ["文字・画面", "文字，アプリの画面，ゲームなど", "40枚，1280×720", "SCID [1]"],
        ["図形", "単色の図形と黒い線", "24枚，768×512", "合成"],
        ["線画", "カラーの線画(背景にDIV2Kを含む)", "24枚，256×256", "SYNLA Plus [2]"],
        ["乱数画像", "各画素を一様乱数で決定", "24枚，768×512", "合成"]],
        col_w=[1.7, 3.9, 2.0, 2.6], size=17, row_h=430000, left_cols=(0, 1, 2, 3))


def slide_method(prs):
    """評価方法．"""
    s = new_slide(prs, "評価方法", notes=(
        "評価方法です．前回学習した 2 つの構造の AE と V をそのまま使い，AE 単体と，VP-CAE の 3 つのビットレートを比べました．"
        "指標は前回と同じ PSNR，SSIM，MS-SSIM に加え，特徴量を Va で近似したときの相対誤差も見ました．"))
    table(s, X0, Y0 + 100000, W0, [
        ["項目", "条件"],
        ["モデル", "前回学習したAE(3層構造，Theis構造，各3 seed)と$\\mathbf{V}$"],
        ["比較する条件", "AE単体(量子化なし)，VP-CAE 0.5，1.0，2.0 bpp"],
        ["指標", "PSNR，SSIM，MS-SSIM，特徴量の近似の相対誤差"],
        ["集計", "seedごとに画像の平均 → 3 seedの平均と標準偏差"]],
        col_w=[2.2, 7.8], size=20, row_h=560000, left_cols=(0, 1))
    text_box(s, X0, Y0 + 3200000, W0, 1500000, [
        "・Kodak24も同じ手順で評価し直し，前回の値と一致することを確認",
        "・PSNRの3 seedの標準偏差は全ての条件で0.4 dB以下"], space_after=8)


def slide_ae(prs):
    """AE 単体の PSNR．"""
    lo = min(drop(x, a, "ae_only") for x in OOD for a in ("3layer", "theis"))
    hi = max(drop(x, a, "ae_only") for x in OOD for a in ("3layer", "theis"))
    s = new_slide(prs, f"AE単体: 写真以外で{lo:.0f}〜{hi:.0f} dB低下", notes=(
        f"量子化しない AE 単体の PSNR です．写真以外の文字・画面，図形，線画では，Kodak24 より {lo:.0f} から {hi:.0f} dB 下がりました．"
        "それでも 31 から 39 dB あります．乱数画像は 13 dB 台で，ほとんど再現できていません．"
        "Theis 構造は全てのセットで 3 層構造より高いですが，差は写真で最も大きく，写真以外では縮みました．"))
    picture(s, FIG / "fig_ae_psnr.png", X0, Y0 + 50000, w=8000000)
    d = {x: v(x, "theis", "ae_only") - v(x, "3layer", "ae_only") for x in ["kodak", "scid", "shapes", "synla", "noise"]}
    text_box(s, X0 + 8100000, Y0 + 150000, W0 - 8100000, 3800000, [
        ("Theis構造 − 3層構造", 20),
        *[(f"・{SET_NAME[x]}: {d[x]:+.1f} dB", 20) for x in d],
        ("", 10),
        ("**写真で最も差が大きい**", 20)], space_after=4)
    text_box(s, X0, Y0 + 3750000, W0, 1600000, [
        ("・写真以外でも31〜39 dBを保つ．乱数画像はほぼ再現できない(13 dB台)", 22),
        ("・Theis構造の強みの一部は，写真の性質に依存している可能性", 22)], space_after=6)


def crop_grid(slide, rows, cols, x0, y0, img, label_w=1300000, gap=60000, size=12, head=15):
    """切り出し画像を格子状に並べる（行: セット，列: 条件）．

    Args:
        slide: スライド．
        rows (list[str]): セット．
        cols (list[tuple[str, str]]): (切り出しの名前, 見出し)．
        x0, y0 (int): 左上（EMU）．
        img (int): 画像の一辺（EMU）．
        label_w (int): 行の見出しの幅（EMU）．
        gap (int): 画像の間隔（EMU）．
        size (int): 画像の下の文字の大きさ [pt]．
        head (int): 列の見出しの文字の大きさ [pt]．
    """
    for j, (_, title) in enumerate(cols):
        text_box(slide, x0 + label_w + j * (img + gap) - 60000, y0, img + 120000, 520000,
                 [(ln, head) for ln in title.split("\n")], align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.BOTTOM, space_after=0)
    y = y0 + 540000
    for st in rows:
        text_box(slide, x0, y, label_w, img, [(SET_NAME[st], 17)], align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE,
                 space_after=0)
        ex = N["examples"][st]
        for j, (key, _) in enumerate(cols):
            x = x0 + label_w + j * (img + gap)
            picture(slide, FIG / f"crop_{st}_{key}.png", x, y, w=img, h=img)
            if key != "orig":
                text_box(slide, x - 40000, y + img, img + 80000, 260000, [(f"{ex[key]:.1f} dB", size)],
                         align=PP_ALIGN.CENTER, space_after=0)
        y += img + 270000


def slide_ae_images(prs):
    """AE 単体の復元画像．"""
    s = new_slide(prs, "AE単体の復元画像: 写真以外でも見た目はほぼ同じ", notes=(
        "AE 単体の復元画像です．各セットで，Theis 構造の PSNR が中央値の画像を選び，中央を拡大しました．"
        "文字・画面，図形，線画のどれも，原画像とほとんど見分けがつきません．文字の輪郭も保たれています．"
        "PSNR が下がったのは，輪郭の付近の小さな誤差によると考えられます．"))
    crop_grid(s, OOD, [("orig", "原画像"), ("ae_3layer", "AE単体\n(3層構造)"), ("ae_theis", "AE単体\n(Theis構造)")],
              X0, Y0 + 20000, 1250000)
    text_box(s, X0 + 5600000, Y0 + 1200000, W0 - 5600000, 3200000, [
        ("・どのセットも，原画像とほぼ見分けがつかない", 22),
        ("・文字の輪郭も保たれる", 22),
        ("・PSNRの低下は，輪郭の付近の小さな誤差によると考えられる", 22)], space_after=10)
    text_box(s, X0, Y0 + 5200000, W0, 350000, [("seed 0，中央の128×128画素を拡大．下は画像全体のPSNR", 14)], space_after=0)


def slide_vp(prs):
    """VP-CAE の PSNR．"""
    conds = ["Dt32", "Dt64", "Dt128"]
    lo = min(drop(x, a, c) for x in OOD for a in ("3layer", "theis") for c in conds)
    hi = max(drop(x, a, c) for x in OOD for a in ("3layer", "theis") for c in conds)
    s = new_slide(prs, f"VP-CAE: 写真以外で{lo:.1f}〜{hi:.1f} dB低下", notes=(
        f"VP-CAE の PSNR です．文字・画面，図形，線画では，Kodak24 より {lo:.1f} から {hi:.1f} dB 下がりました．"
        "AE 単体ほど下がらないのは，VP-CAE ではもともと近似による低下が大きく，画像の種類の差が相対的に小さく見えるためです．"
        "PSNR では，全てのセット，全てのビットレートで Theis 構造が 3 層構造を上回りました．"))
    picture(s, FIG / "fig_vp_psnr.png", X0 + 800000, Y0 + 30000, h=4250000)
    text_box(s, X0, Y0 + 4400000, W0, 1100000, [
        ("・AE単体より低下が小さい: もともと近似による低下が大きいため", 22),
        ("・PSNRでは，全てのセットとビットレートでTheis構造が3層構造を上回る", 22)], space_after=4)


def slide_vp_images(prs):
    """VP-CAE の復元画像．"""
    s = new_slide(prs, "VP-CAE: どの種類でも8×8画素ごとにノイズ", notes=(
        "VP-CAE の復元画像です．Kodak24 と同じく，どの種類でも 8×8 画素ごとに色の付いたノイズが出ます．"
        "文字は，にじみますが読める程度に残っています．図形では平坦な領域にノイズが目立ち，輪郭がぼけています．"))
    ex = N["examples"]
    crop_grid(s, OOD, [("orig", "原画像"), ("vp_3layer_1.0", "3層構造\n1.0 bpp"), ("vp_theis_1.0", "Theis構造\n1.0 bpp"),
                       ("vp_theis_2.0", "Theis構造\n2.0 bpp")], X0, Y0 + 20000, 1250000)
    text_box(s, X0 + 7050000, Y0 + 1200000, W0 - 7050000, 3200000, [
        ("・どの種類でも8×8画素ごとの色の付いたノイズ", 20),
        ("・文字はにじむが読める", 20),
        ("・図形は平坦な領域のノイズが目立ち，輪郭がぼける", 20)], space_after=10)
    text_box(s, X0, Y0 + 5200000, W0, 350000, [("seed 0，中央の128×128画素を拡大．下は画像全体のPSNR．列の見出しのbppはVP-CAEのビットレート", 14)], space_after=0)
    assert all(k in ex for k in OOD)


def slide_relerr(prs):
    """近似の誤差．"""
    s = new_slide(prs, "近似の誤差: 線画では写真の約2倍", notes=(
        "特徴量を Va で近似したときの相対誤差です．線画では，Kodak24 の約 1.7 から 2.2 倍になりました．"
        "V は写真の特徴量で学習しているので，線画の特徴量はその分布から外れていると考えられます．"
        "文字・画面と図形では，3 層構造では写真と同程度以下で，近似の誤差はあまり増えていません．"
        "それでも PSNR は下がっているので，AE 自体が鋭い輪郭や平坦な色を苦手としていることも影響していると考えられます．"))
    rows = [["構造", "bpp", "Kodak24", "文字・画面", "図形", "線画"]]
    for a, label in (("3layer", "3層構造"), ("theis", "Theis構造")):
        for c, b in (("Dt32", "0.5"), ("Dt64", "1.0"), ("Dt128", "2.0")):
            vals = [f"{v(x, a, c, 'rel_err'):.3f}" for x in ["kodak", "scid", "shapes", "synla"]]
            vals[3] = f"**{vals[3]}**"
            rows.append([label, b, *vals])
    table(s, X0, Y0 + 100000, W0, rows, col_w=[2, 1.2, 1.7, 1.7, 1.7, 1.7], size=18, row_h=430000)
    text_box(s, X0, Y0 + 3200000, W0, 2200000, [
        ("相対誤差 = $\\|\\mathbf{z}-\\boldsymbol{\\mu}-\\mathbf{V}\\mathbf{a}\\|^2/\\|\\mathbf{z}-\\boldsymbol{\\mu}\\|^2$，3 seedの平均", 16),
        ("・線画はKodak24の約1.7〜2.2倍: $\\mathbf{V}$を写真で学習した影響", 22),
        ("・文字・画面と図形は，写真と同程度(3層構造)〜1.4倍(Theis構造)", 22),
        ("　→ PSNRの低下は，AE自体が輪郭や平坦な色を苦手とすることにもよる", 22)], space_after=6)


def slide_ssim(prs):
    """文字・画面の 2.0 bpp での SSIM の逆転．"""
    s = new_slide(prs, "文字・画面の2.0 bppではSSIMで3層構造が上回る", notes=(
        "唯一，Theis 構造が全ての指標で上回らなかった条件です．文字・画面の 2 bpp では，PSNR は Theis 構造が高いですが，"
        "SSIM と MS-SSIM は 3 層構造が高くなりました．差は seed のばらつきより大きく，画像ごとに見ても Theis 構造が勝つのは半分以下です．"
        "理由はまだ調べていませんが，平坦な背景でのノイズの出方の違いが関係している可能性があります．"))
    rows = [["bpp", "指標", "3層構造", "Theis構造"]]
    for c, b in (("Dt32", "0.5"), ("Dt64", "1.0"), ("Dt128", "2.0")):
        for m, name, nd in (("psnr", "PSNR [dB]", 2), ("ssim", "SSIM", 3), ("msssim", "MS-SSIM", 3)):
            a3, at = v("scid", "3layer", c, m), v("scid", "theis", c, m)
            f3, ft = f"{a3:.{nd}f}", f"{at:.{nd}f}"
            if a3 > at:
                f3 = f"**{f3}**"
            rows.append([b, name, f3, ft])
    table(s, X0, Y0 + 50000, 6400000, rows, col_w=[1, 2, 1.6, 1.6], size=16, row_h=410000)
    text_box(s, X0 + 6600000, Y0 + 300000, W0 - 6600000, 4500000, [
        ("文字・画面(SCID)，3 seedの平均", 16),
        ("・2.0 bppのSSIMとMS-SSIMだけ3層構造が高い", 20),
        ("・差はseedの標準偏差(0.003以下)より大きい", 20),
        ("・画像ごとにTheis構造が上回った枚数(40枚中): PSNR 39，SSIM 19，MS-SSIM 17", 20),
        ("・理由は未調査(平坦な背景のノイズの出方の違い?)", 20)], space_after=8)


def slide_discussion(prs):
    """考察．"""
    s = new_slide(prs, "考察", notes=(
        "考察です．AE 単体は，文字や図形のように画素に相関がある画像なら，見た目ではほとんど変わらない復元ができました．"
        "ただし PSNR は写真より 8 から 14 dB 低く，乱数画像には対応できません．"
        "Theis 構造は写真で特に強く，そのパラメータの多さが写真の統計に合わせることに使われている可能性があります．"
        "VP-CAE は，線画で近似の誤差が増えていて，V を写真で学習していることの影響が見えます．"))
    text_box(s, X0, Y0, W0, 2500000, [
        "AE単体",
        "・画素に相関がある画像なら，見た目はほぼ再現できる(PSNRは8〜14 dB低下)",
        "・画素に相関がない乱数画像には対応できない",
        "・Theis構造の多いパラメータが，写真の統計に合わせることに使われている可能性"], size=24, space_after=6)
    text_box(s, X0, Y0 + 2700000, W0, 2500000, [
        "VP-CAE",
        "・画像の種類による低下は，近似による低下より小さい",
        "・線画では近似の誤差が増える: $\\mathbf{V}$を写真で学習した影響",
        "・写真以外が主な対象なら，その種類で$\\mathbf{V}$を学習し直す効果を調べる必要"], size=24, space_after=6)


def slide_summary(prs):
    """まとめと今後の課題．"""
    s = new_slide(prs, "まとめと今後の課題", notes=(
        "まとめです．写真で学習した AE は，写真以外の画像にもある程度対応できますが，PSNR は大きく下がります．"
        "Theis 構造の強みは写真で最も大きくなりました．VP-CAE は，どの種類でも 8×8 画素ごとのノイズが出ます．"
        "今後は，SSIM が逆転した理由の調査と，種類ごとに V を学習し直す効果を調べたいと考えています．"))
    text_box(s, X0, Y0, W0, 2700000, [
        "まとめ",
        "・AE単体は，写真以外(文字・画面，図形，線画)にもある程度対応できる",
        "・Theis構造の強みは写真で最も大きく，写真以外では3層構造との差が縮む",
        "・VP-CAEは，どの種類でも8×8画素ごとのノイズが出る"], size=24, space_after=6)
    text_box(s, X0, Y0 + 2850000, W0, 2500000, [
        "今後の課題",
        "・文字・画面でSSIMとMS-SSIMが逆転した理由の調査",
        "・種類ごとに$\\mathbf{V}$を学習し直す効果",
        "・実際のイラストや図での評価(図形は合成)"], size=24, space_after=6)


def slide_references(prs):
    """参考文献．"""
    s = new_slide(prs, "参考文献", notes=(
        "評価に使ったデータセットの出典です．SCID は，配布ページと論文の両方を引用するよう求められています．"
        "SYNLA Plus は論文がないので，GitHub の配布元を示しました．"))
    text_box(s, X0, Y0 + 100000, W0, 4800000, [
        ("[1] Z. Ni, L. Ma, H. Zeng, J. Chen, C. Cai, and K.-K. Ma, \"ESIM: Edge Similarity for Screen Content Image "
         "Quality Assessment,\" IEEE Transactions on Image Processing, vol. 26, no. 10, pp. 4818-4831, 2017.", 20),
        ("　　データセット(SCID): https://eezkni.github.io/publications/ESIM.html", 18),
        ("", 10),
        ("[2] bloc97, \"SYNLA Plus (SYNLA+) Dataset,\" GitHub repository, v1.0, 2021.", 20),
        ("　　https://github.com/bloc97/SYNLA-Plus (MIT License，2026年12月8日取得)", 18)], space_after=6)


def slide_appendix_table(prs):
    """補足: PSNR の全ての値．"""
    s = new_slide(prs, "補足: PSNRの全ての値", notes="補足です．全てのセットと条件の PSNR です．括弧内は Kodak24 との差です．")
    sets = ["kodak", "scid", "shapes", "synla", "noise"]
    rows = [["構造", "条件", *[SET_NAME[x] for x in sets]]]
    for a, label in (("3layer", "3層構造"), ("theis", "Theis構造")):
        for c, name in (("ae_only", "AE単体"), ("Dt32", "0.5 bpp"), ("Dt64", "1.0 bpp"), ("Dt128", "2.0 bpp")):
            rows.append([label, name] + [f"{v(x, a, c):.2f}" if x == "kodak" else f"{v(x, a, c):.2f}({-drop(x, a, c):+.1f})"
                                         for x in sets])
    table(s, X0, Y0 + 50000, W0, rows, col_w=[1.5, 1.4, 1.3, 1.8, 1.8, 1.8, 1.8], size=15, row_h=430000)
    text_box(s, X0, Y0 + 4050000, W0, 400000, [("PSNR [dB]，3 seedの平均．括弧内はKodak24との差", 16)])


def slide_appendix_noise(prs):
    """補足: 乱数画像．"""
    t = v("noise", "theis", "ae_only")
    s = new_slide(prs, "補足: 乱数画像はほぼ再現できない", notes=(
        "補足です．乱数画像は，隣り合う画素に相関がないので，192 個の画素値を 96 次元で表すことはそもそもできません．"
        f"AE 単体でも {t:.1f} dB で，一様な灰色を出力したときの理論値の約 10.8 dB をわずかに上回る程度です．"))
    picture(s, FIG / "crop_noise_orig.png", X0 + 300000, Y0 + 300000, w=1900000, h=1900000)
    picture(s, FIG / "crop_noise_ae_theis.png", X0 + 2400000, Y0 + 300000, w=1900000, h=1900000)
    picture(s, FIG / "crop_noise_vp_theis_1.0.png", X0 + 4500000, Y0 + 300000, w=1900000, h=1900000)
    for x, label in ((X0 + 300000, "原画像"), (X0 + 2400000, f"AE単体(Theis)\n{t:.1f} dB"),
                     (X0 + 4500000, f"VP-CAE(Theis)\n1.0 bpp: {v('noise', 'theis', 'Dt64'):.1f} dB")):
        text_box(s, x - 100000, Y0 + 2230000, 2100000, 600000, [(ln, 16) for ln in label.split("\n")], align=PP_ALIGN.CENTER,
                 space_after=0)
    text_box(s, X0 + 6700000, Y0 + 300000, W0 - 6700000, 3500000, [
        ("・隣り合う画素に相関がない", 20),
        ("・8×8×3 = 192個の画素値を96次元で表すことはできない", 20),
        ("・一様な灰色を出力したときのPSNRは約10.8 dB", 20),
        (f"・AE単体({v('noise', '3layer', 'ae_only'):.1f}〜{t:.1f} dB)もわずかに上回るだけ", 20)], space_after=8)


def main():
    """スライドを作って保存する．"""
    prs = Presentation(str(TEMPLATE))
    remove_template_slides(prs)
    for f in (slide_title, slide_goal, slide_sets, slide_method, slide_ae, slide_ae_images, slide_vp, slide_vp_images,
              slide_relerr, slide_ssim, slide_discussion, slide_summary, slide_references, slide_appendix_table, slide_appendix_noise):
        f(prs)
    prs.save(str(OUT_PPTX))
    print(f"[slides] {OUT_PPTX}({len(prs.slides)} 枚)")


if __name__ == "__main__":
    main()
