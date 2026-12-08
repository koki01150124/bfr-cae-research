"""order_014：order_013（BP-AE）の発表スライドを research.pptx のテンプレートから作る．

・テンプレートのレイアウト（タイトル スライド，タイトルとコンテンツ）を用い，サンプルのスライドは削除する．
・本文は BIZ UDGothic のテキストボックスで，28 pt（本文），24 pt（注釈），20 pt（表）とする．箇条書きは「・」を用いる．
・数式は LaTeX → MathML（latex2mathml）→ OMML（mathml2omml）で変換し，a14:m のネイティブ数式として挿入する．
  数式を含む図形は mc:AlternateContent で包み，Fallback には数式の文字だけを残す（テンプレートと同じ形式）．
・数値は outputs/ex002_div2k_ae_binary_pattern/ の結果ファイルから読み込む（図は make_bp_ae_figures.py で作成）．

実行例（python-pptx は pptx-render の仮想環境にある）:
    .ai/pptx-render/.venv_render/bin/python programs/slides/build_bp_ae_slides.py
"""

import copy
import json
import re
from pathlib import Path

import latex2mathml.converter
import mathml2omml
from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.shapes import PP_PLACEHOLDER
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Pt

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / ".ai" / "ai-pptx-kit" / "templates" / "research.pptx"
EXP = ROOT / "outputs" / "ex002_div2k_ae_binary_pattern"
FIG = EXP / "figures" / "slides"
OUT_PPTX = ROOT / "slides" / "20261201_bp_ae" / "slides_bp_ae_20261201.pptx"

FONT = "BIZ UDGothic"
RED = RGBColor(0xFF, 0x00, 0x00)
BLACK = RGBColor(0x00, 0x00, 0x00)
X0, Y0, W0, H0 = 125969, 813577, 11940062, 5563759  # テンプレートのコンテンツ領域（EMU）
NS_A = "http://schemas.openxmlformats.org/drawingml/2006/main"
NS_A14 = "http://schemas.microsoft.com/office/drawing/2010/main"
NS_M = "http://schemas.openxmlformats.org/officeDocument/2006/math"
NS_MC = "http://schemas.openxmlformats.org/markup-compatibility/2006"
TBL_DATA = "{5C22544A-7EE6-4342-B048-85BDC9FD1C3A}"  # 中間スタイル 2 - アクセント 1（テンプレートの表）
TBL_ALG = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"   # スタイルなし，グリッド線なし（テンプレートのアルゴリズム）


# ---------------------------------------------------------------- 数式
def latex_to_omath(latex, size):
    """LaTeX を a14:m（OMML）要素に変換する．

    Args:
        latex (str): LaTeX の数式（$ は含めない）．
        size (int): 文字の大きさ [pt]．
    Returns:
        lxml.etree._Element: a14:m 要素．
    """
    omml = mathml2omml.convert(latex2mathml.converter.convert(latex))
    wrapped = f'<a14:m xmlns:a14="{NS_A14}" xmlns:m="{NS_M}" xmlns:a="{NS_A}">{omml}</a14:m>'
    el = etree.fromstring(wrapped.replace("<m:oMath>", f'<m:oMath xmlns:m="{NS_M}">', 1))
    accents_to_acc(el)
    for r in el.iter(f"{{{NS_M}}}r"):
        rpr = etree.Element(f"{{{NS_A}}}rPr", lang="en-US", altLang="ja-JP", sz=str(size * 100))
        m_rpr = r.find(f"{{{NS_M}}}rPr")
        sty = m_rpr.find(f"{{{NS_M}}}sty").get(f"{{{NS_M}}}val") if m_rpr is not None and \
            m_rpr.find(f"{{{NS_M}}}sty") is not None else "i"
        if sty in ("p", "b"):
            rpr.set("i", "0")  # 立体（PowerPoint と同じく a:rPr にも明示する）
        if sty in ("b", "bi"):
            rpr.set("b", "1")
        etree.SubElement(rpr, f"{{{NS_A}}}latin", typeface="Cambria Math")
        r.insert(0 if m_rpr is None else 1, rpr)
    return el


ACCENTS = {"~": "\u0303", "^": "\u0302", "¯": "\u0305", "‾": "\u0305", "˙": "\u0307"}


def accents_to_acc(el):
    """mathml2omml が m:limUpp で表す \\tilde や \\hat を，OMML のアクセント（m:acc）に置き換える．

    Args:
        el (lxml.etree._Element): a14:m 要素（その場で変更する）．
    """
    for lu in list(el.iter(f"{{{NS_M}}}limUpp")):
        lim = lu.find(f"{{{NS_M}}}lim")
        ts = [t.text for t in lim.iter(f"{{{NS_M}}}t")]
        if len(ts) != 1 or ts[0] not in ACCENTS:
            continue
        acc = etree.Element(f"{{{NS_M}}}acc")
        pr = etree.SubElement(acc, f"{{{NS_M}}}accPr")
        etree.SubElement(pr, f"{{{NS_M}}}chr").set(f"{{{NS_M}}}val", ACCENTS[ts[0]])
        acc.append(lu.find(f"{{{NS_M}}}e"))
        lu.getparent().replace(lu, acc)


def wrap_math(shape_el):
    """数式を含む図形を mc:AlternateContent（Choice：数式，Fallback：数式の文字のみ）で包む．

    Args:
        shape_el (lxml.etree._Element): p:sp または p:graphicFrame．
    """
    if shape_el.find(f".//{{{NS_A14}}}m") is None:
        return
    parent = shape_el.getparent()
    idx = parent.index(shape_el)
    fallback_el = copy.deepcopy(shape_el)
    for m in list(fallback_el.iter(f"{{{NS_A14}}}m")):
        text = "".join(t.text or "" for t in m.iter(f"{{{NS_M}}}t"))
        run = etree.Element(qn("a:r"))
        etree.SubElement(run, qn("a:rPr"), lang="en-US")
        etree.SubElement(run, qn("a:t")).text = text
        m.getparent().replace(m, run)
    ac = etree.Element(f"{{{NS_MC}}}AlternateContent", nsmap={"mc": NS_MC})
    choice = etree.SubElement(ac, f"{{{NS_MC}}}Choice", nsmap={"a14": NS_A14}, Requires="a14")
    fallback = etree.SubElement(ac, f"{{{NS_MC}}}Fallback")
    parent.remove(shape_el)
    choice.append(shape_el)
    fallback.append(fallback_el)
    parent.insert(idx, ac)


# ---------------------------------------------------------------- 文字
def fill_paragraph(p, text, size, color=BLACK, bold=False, align=None):
    """段落に文字を書く．$...$ は数式，**...** は赤字の強調とする．

    Args:
        p (pptx.text.text._Paragraph): 段落．
        text (str): 文字列．
        size (int): 文字の大きさ [pt]．
        color (RGBColor): 文字の色．
        bold (bool): 太字にするか．
        align (PP_ALIGN | None): 揃え．
    """
    if align is not None:
        p.alignment = align
    for i, part in enumerate(re.split(r"(\$[^$]+\$)", text)):
        if not part:
            continue
        if part.startswith("$") and part.endswith("$"):
            p._p.append(latex_to_omath(part[1:-1], size))
            continue
        for j, seg in enumerate(re.split(r"(\*\*[^*]+\*\*)", part)):
            if not seg:
                continue
            emph = seg.startswith("**") and seg.endswith("**")
            run = p.add_run()
            run.text = seg[2:-2] if emph else seg
            f = run.font
            f.size, f.bold, f.name = Pt(size), bold, FONT
            f.color.rgb = RED if emph else color
            rpr = run._r.get_or_add_rPr()
            ea = rpr.find(qn("a:ea"))
            if ea is None:
                ea = etree.SubElement(rpr, qn("a:ea"))
            ea.set("typeface", FONT)


def text_box(slide, x, y, w, h, lines, size=28, align=None, anchor=MSO_ANCHOR.TOP, space_after=6):
    """テキストボックスを置く．

    Args:
        slide: スライド．
        x, y, w, h (int): 位置と大きさ（EMU）．
        lines (list[str | tuple[str, int]]): 段落．tuple は (文字列, 文字の大きさ)．
        size (int): 既定の文字の大きさ [pt]．
        align (PP_ALIGN | None): 揃え．
        anchor (MSO_ANCHOR): 縦方向の配置．
        space_after (int): 段落後の間隔 [pt]．
    Returns:
        pptx.shapes.autoshape.Shape: 図形．
    """
    box = slide.shapes.add_textbox(Emu(x), Emu(y), Emu(w), Emu(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for i, line in enumerate(lines):
        text, sz = (line, size) if isinstance(line, str) else line
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        fill_paragraph(p, text, sz, align=align)
    wrap_math(box._element)
    return box


def rect(slide, x, y, w, h, lines, size=24, rounded=True, fill=None, line_color=BLACK):
    """枠付きの四角形（テンプレートの BOX と同じ白地・黒枠）に文字を書く．"""
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE,
                                 Emu(x), Emu(y), Emu(w), Emu(h))
    if rounded:
        shp.adjustments[0] = 0.08
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill or RGBColor(0xFF, 0xFF, 0xFF)
    shp.line.color.rgb = line_color
    shp.line.width = Pt(1.25)
    shp.shadow.inherit = False
    tf = shp.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, m, Emu(45720))
    for i, line in enumerate(lines):
        text, sz, al = (line, size, "center") if isinstance(line, str) else (tuple(line) + ("center",))[:3]
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        fill_paragraph(p, text, sz, align=PP_ALIGN.LEFT if al == "left" else PP_ALIGN.CENTER)
    wrap_math(shp._element)
    return shp


def arrow(slide, x1, y1, x2, y2, width=2.0):
    """矢印（終点に三角形）を引く．"""
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Emu(x1), Emu(y1), Emu(x2), Emu(y2))
    c.line.color.rgb = BLACK
    c.line.width = Pt(width)
    ln = c.line._get_or_add_ln()
    etree.SubElement(ln, qn("a:tailEnd"), type="triangle", w="med", len="med")
    return c


def eq_number(slide, y, h, label):
    """式番号を右側に置く（テンプレートと同じ 24 pt のテキストボックス）．"""
    text_box(slide, 11118380, y, 947651, h, [label], size=24, align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE)


# ---------------------------------------------------------------- 表
def table(slide, x, y, w, rows, col_w, size=20, row_h=420000, header=True, left_cols=(0,)):
    """データの表（テンプレートの中間スタイル 2 - アクセント 1）を置く．

    Args:
        rows (list[list[str]]): セルの文字列（$...$ と **...** を使える）．
        col_w (list[float]): 列幅の比．
        left_cols (tuple[int]): 本文の行を左揃えにする列（それ以外は中央揃え．見出しの行は中央揃え）．
    """
    gf = slide.shapes.add_table(len(rows), len(rows[0]), Emu(x), Emu(y), Emu(w), Emu(row_h * len(rows)))
    tbl = gf.table
    tbl._tbl.tblPr.find(qn("a:tableStyleId")).text = TBL_DATA
    tbl.first_row = header
    total = sum(col_w)
    for j, cw in enumerate(col_w):
        tbl.columns[j].width = Emu(int(w * cw / total))
    for i, row in enumerate(rows):
        tbl.rows[i].height = Emu(row_h)
        for j, text in enumerate(row):
            cell = tbl.cell(i, j)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            for m in ("margin_top", "margin_bottom"):
                setattr(cell, m, Emu(30000))
            p = cell.text_frame.paragraphs[0]
            fill_paragraph(p, text, size, color=RGBColor(0xFF, 0xFF, 0xFF) if (header and i == 0) else BLACK,
                           align=PP_ALIGN.LEFT if (j in left_cols and not (header and i == 0)) else PP_ALIGN.CENTER)
    wrap_math(gf._element)
    return gf


def algorithm_table(slide, x, y, w, rows, size=20, row_h=380000):
    """アルゴリズムの表（テンプレートと同じく，罫線のみで各行の上下に線）を置く．

    Args:
        rows (list[list[str]]): 各行の段落（行ごとに複数の段落を持てる）．
    """
    gf = slide.shapes.add_table(len(rows), 1, Emu(x), Emu(y), Emu(w), Emu(row_h * len(rows)))
    tbl = gf.table
    tbl._tbl.tblPr.find(qn("a:tableStyleId")).text = TBL_ALG
    tbl.columns[0].width = Emu(w)
    for i, paras in enumerate(rows):
        cell = tbl.cell(i, 0)
        tbl.rows[i].height = Emu(row_h * len(paras))
        for k, text in enumerate(paras):
            p = cell.text_frame.paragraphs[0] if k == 0 else cell.text_frame.add_paragraph()
            fill_paragraph(p, text, size)
        tcPr = cell._tc.get_or_add_tcPr()
        for tag in ("a:lnT", "a:lnB"):
            ln = etree.SubElement(tcPr, qn(tag), w="12700", cap="flat", cmpd="sng", algn="ctr")
            sf = etree.SubElement(ln, qn("a:solidFill"))
            etree.SubElement(sf, qn("a:schemeClr"), val="tx1")
            etree.SubElement(ln, qn("a:prstDash"), val="solid")
        sf = etree.SubElement(tcPr, qn("a:solidFill"))
        etree.SubElement(sf, qn("a:schemeClr"), val="bg1")
    wrap_math(gf._element)
    return gf


# ---------------------------------------------------------------- スライド
def remove_template_slides(prs):
    """テンプレートのサンプルのスライドを全て削除する（レイアウトとマスターは残す）．"""
    sld_ids = prs.slides._sldIdLst
    for sld_id in list(sld_ids):
        prs.part.drop_rel(sld_id.rId)
        sld_ids.remove(sld_id)


def add_slide_number(slide, num):
    """レイアウトのスライド番号のプレースホルダーを複製し，番号のフィールドを置く．"""
    for ph in slide.slide_layout.placeholders:
        if ph.placeholder_format.type == PP_PLACEHOLDER.SLIDE_NUMBER:
            el = copy.deepcopy(ph._element)
            for t in el.iter(qn("a:t")):
                t.text = str(num)
            slide.shapes._spTree.append(el)
            return


def new_slide(prs, title, notes=None):
    """「タイトルとコンテンツ」のスライドを作る（本文のプレースホルダーは削除する）．"""
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = title
    for ph in list(slide.placeholders):
        if ph.placeholder_format.idx != 0:
            ph._element.getparent().remove(ph._element)
    add_slide_number(slide, len(prs.slides))
    if notes:
        slide.notes_slide.notes_text_frame.text = notes
    return slide


def picture(slide, path, x, y, w=None, h=None):
    """画像を置く．"""
    return slide.shapes.add_picture(str(path), Emu(x), Emu(y), Emu(w) if w else None, Emu(h) if h else None)


def load_numbers():
    """スライドに載せる数値を結果ファイルから読み込む．"""
    n = json.load(open(FIG / "numbers.json"))

    def summ(tag, lp):
        return json.load(open(EXP / "bp_ae" / tag / f"lam{lp:g}" / "summary.json"))

    n["prelim"] = {name: {lp: summ(f"prelim_{name}", lp) for lp in (0.0, 0.1)
                          if (EXP / "bp_ae" / f"prelim_{name}" / f"lam{lp:g}").exists()}
                   for name in ("v1_bern", "v0.125_bern", "v0.0156_bern")}
    n["main"] = {lp: summ("main", lp) for lp in (0.0, 0.001, 0.01, 0.1)}
    n["supp"] = summ("main_v0.0156", 0.0)
    n["timing"] = json.load(open(EXP / "timing_warm.json"))
    n["stats"] = json.load(open(EXP / "features" / "stats.json"))
    n["evalfull"] = {k: json.load(open(EXP / "eval" / f"{k}.json"))["mean"]
                     for k in ("bp_main_lam0", "bp_main_lam0.1", "bp_main_v0.0156_lam0", "ae", "cae")}
    n["cfg"] = json.load(open(EXP / "ae" / "lr0.0001_bs32" / "0" / "config.json"))
    return n


def slide_title(prs):
    """表紙．"""
    slide = prs.slides.add_slide(prs.slide_layouts[0])
    slide.shapes.title.text = "ベクトルパターンの和による二値表現を\n用いた画像圧縮の実現性の検証"
    for p in slide.shapes.title.text_frame.paragraphs:
        for r in p.runs:
            r.font.size = Pt(36)
    sub = slide.placeholders[1]
    sub.text = "湘南工科大学 AI R&D Center\n○発表者氏名"
    for ph in list(slide.placeholders):
        if ph.placeholder_format.type in (PP_PLACEHOLDER.DATE, PP_PLACEHOLDER.FOOTER):
            ph._element.getparent().remove(ph._element)
    add_slide_number(slide, 1)
    slide.notes_slide.notes_text_frame.text = (
        "山富先輩が提案した，特徴量をベクトルパターンの和で表して二値のフラグを送る画像圧縮の方式を実装し，"
        "その実現性を検証した結果を報告します．")


def slide_background(prs):
    """研究背景．"""
    s = new_slide(prs, "研究背景：二値の潜在表現による画像圧縮", notes=(
        "深層学習の画像圧縮では，画像を Encoder で潜在表現に変換し，それを二値の符号にして送る方法があります．"
        "二値 CAE は Encoder の出力を閾値で 0 と 1 にしますが，量子化は微分できないため勾配を近似して学習します．"
        "また，1 ビットは閾値の上か下かしか表せません．"))
    text_box(s, X0, Y0, W0, 1100000, [
        "・画像を潜在表現に変換し，二値の符号で送る深層画像圧縮",
        "・二値CAE：Encoderの出力を閾値で0 / 1に量子化"])
    y, h, w = 2350000, 900000, 1650000
    xs = [X0 + 100000 + i * 2350000 for i in range(5)]
    labels = [["画像", "$\\mathbf{X}$"], ["Encoder"], ["Sigmoid", "閾値 0.5"], ["二値の符号", "$\\{0,1\\}^{D}$"], ["Decoder"]]
    for i, (x, lab) in enumerate(zip(xs, labels)):
        rect(s, x, y, w, h, lab, size=24, rounded=i not in (0, 3))
        if i < 4:
            arrow(s, x + w, y + h // 2, xs[i + 1], y + h // 2)
    arrow(s, xs[4] + w, y + h // 2, xs[4] + w + 250000, y + h // 2)
    text_box(s, xs[4] + w + 260000, y + 150000, 700000, 600000, ["$\\hat{\\mathbf{X}}$"], size=28)
    text_box(s, X0, 3650000, W0, 2000000, [
        "・量子化は微分できない",
        ("　→ 勾配を近似（Straight-Through Estimator）して学習する", 24),
        "・1ビットは「閾値の上か下か」しか表せない",
        ("　→ 実数の特徴量を二値でどう表すかが圧縮の性能を左右する", 24)])


def slide_objective(prs):
    """研究目的．"""
    s = new_slide(prs, "研究目的：BP-AEの実現性の検証", notes=(
        "本研究では，山富先輩が提案した方式を BP-AE と呼んで実装しました．"
        "実数の特徴量を，学習したベクトルパターンの和で近似し，どのパターンを使うかの二値フラグを送ります．"
        "資料の三つの実験，すなわち λ とスパース性，通常 AE との比較，同じビットレートでの二値 CAE との比較を行いました．"))
    text_box(s, X0, Y0, W0, H0, [
        "・山富先輩が提案した画像圧縮の方式（BP-AE）を実装する",
        ("　実数の特徴量を学習した**ベクトルパターンの和**で近似し，", 24),
        ("　どのパターンを使うかの**二値フラグ**を送る", 24),
        "",
        "・3つの実験で実現性を検証する",
        "　1. λを変えたときのスパース性と画質",
        "　2. 通常AE（実数の潜在表現）との画質の比較",
        "　3. 二値CAEとの同じビットレート（2 bpp）での比較"])


def slide_method(prs):
    """BP-AE の処理の流れ．"""
    s = new_slide(prs, "BP-AE：パターンの和で近似してフラグを送る", notes=(
        "送信側では，学習済みの通常 AE の Encoder で，8 × 8 画素ごとに 128 次元の特徴量 z を得ます．"
        "z をパターンの和 Va で近似する二値フラグ a を BCD で求め，128 ビットを送ります．"
        "受信側では Va を計算して Decoder に入力します．V は事前に共有しておきます．"))
    y, h = 1050000, 900000
    boxes = [(X0 + 50000, 1150000, ["画像", "$\\mathbf{X}$"], False), (X0 + 1500000, 1500000, ["Encoder", "$e$"], True),
             (X0 + 3300000, 1600000, ["特徴量", "$\\mathbf{z}\\in\\mathbb{R}^{128}$"], False),
             (X0 + 5200000, 1350000, ["BCD"], True), (X0 + 6850000, 1700000, ["フラグ", "$\\mathbf{a}\\in\\{0,1\\}^{128}$"], False),
             (X0 + 8850000, 1150000, ["$\\mathbf{V}\\mathbf{a}$"], True), (X0 + 10300000, 1500000, ["Decoder", "$d$"], True)]
    for i, (x, w, lab, rnd) in enumerate(boxes):
        rect(s, x, y, w, h, lab, size=22, rounded=rnd)
        if i + 1 < len(boxes):
            arrow(s, x + w, y + h // 2, boxes[i + 1][0], y + h // 2)
    text_box(s, X0 + 6000000, y + h + 30000, 4600000, 450000, [("通信路（128 bit / 8×8画素 = 2 bpp）", 20)],
             align=PP_ALIGN.CENTER)
    text_box(s, X0 + 1500000, 2600000, 9000000, 700000,
             ["$\\mathbf{z}\\approx\\mathbf{V}\\mathbf{a}=\\sum_{i=1}^{\\tilde{D}}a_i\\mathbf{v}_i$"], size=28,
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    eq_number(s, 2600000, 700000, "(1)")
    text_box(s, X0, 3450000, W0, 2900000, [
        ("※ $\\mathbf{z}$：空間位置ごと（8×8画素）の特徴量（$D=128$次元）", 24),
        ("　 $\\mathbf{v}_i$：$i$番目のベクトルパターン，$a_i\\in\\{0,1\\}$：パターンを使うかのフラグ", 24),
        ("　 $\\tilde{D}=128$：パターンの数（＝送信するビット数）", 24),
        "・Encoder $e$ と Decoder $d$ は学習済みの通常AEを固定して共有",
        "・パターン $\\mathbf{V}=[\\mathbf{v}_1,\\ldots,\\mathbf{v}_{\\tilde{D}}]$ は送受信側で事前に共有"])


def slide_training(prs):
    """V と A の学習（交互最適化）．"""
    s = new_slide(prs, "パターンとフラグを交互最適化で学習する", notes=(
        "N 本の学習特徴量を並べた行列 Z を，パターン V とフラグ A の積で近似します．"
        "第 2 項は 1 の数に対する罰則で，λ を大きくするとフラグがスパースになります．"
        "A を固定すると V は最小二乗で解析的に求まりますが，A は二値なので，V を固定して BCD で更新します．"))
    text_box(s, X0 + 1500000, Y0 + 50000, 9000000, 700000,
             ["$\\underset{\\mathbf{V},\\mathbf{A}}{\\min}\\|\\mathbf{Z}-\\mathbf{V}\\mathbf{A}\\|_F^2+\\lambda\\|\\mathbf{A}\\|_1$"],
             size=28, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    eq_number(s, Y0 + 50000, 700000, "(2)")
    text_box(s, X0, 1600000, W0, 1250000, [
        ("※ $\\mathbf{Z}\\in\\mathbb{R}^{D\\times N}$：$N$本の学習特徴量，"
         "$\\mathbf{A}\\in\\{0,1\\}^{\\tilde{D}\\times N}$：フラグ", 24),
        ("　 $\\lambda$：1の数に対する罰則の係数（大きいほどフラグがスパース）", 24)])
    algorithm_table(s, X0, 2900000, 7400000, [
        ["Alg. 交互最適化"],
        ["Req. $\\mathbf{Z}$；学習特徴量，$\\lambda$；罰則の係数，$\\mathbf{V}_0,\\mathbf{A}_0$；初期値"],
        ["For $t=0,1,\\ldots,T-1$ Do",
         "　　$\\mathbf{A}_{t+1}\\leftarrow\\mathrm{BCD}(\\mathbf{Z},\\mathbf{V}_t,\\mathbf{A}_t)$",
         "　　$\\mathbf{V}_{t+1}=\\mathbf{Z}\\mathbf{A}_{t+1}^{+}$"],
        ["Ret. $\\mathbf{V}_T$"]], size=20)
    text_box(s, 7700000, 3000000, 4300000, 3200000, [
        ("・$\\mathbf{A}$を固定", 24),
        ("　→ $\\mathbf{V}$は最小二乗で", 24),
        ("　　解析的に求まる", 24),
        ("　（$\\mathbf{A}^{+}$：擬似逆行列）", 20),
        ("・$\\mathbf{V}$を固定", 24),
        ("　→ $\\mathbf{A}$は二値なので", 24),
        ("　　BCDで更新", 24)])


def slide_bcd(prs):
    """BCD．"""
    s = new_slide(prs, "BCD：目的関数が下がるビットだけを反転する", notes=(
        "BCD では，残差 r を保持しながら，各ビットを反転したときの目的関数の変化量 Δ を計算します．"
        "Δ が負，つまり目的関数が下がる場合だけ反転し，残差を更新します．"
        "128 個の座標を順に走査し，反転が起きなくなるまで繰り返します．画像を送るときも同じ手順で a を求めます．"))
    text_box(s, X0, Y0, W0, 600000, ["・残差 $\\mathbf{r}=\\mathbf{z}-\\mathbf{V}\\mathbf{a}$ を保持して，各ビットを反転したときの変化量を計算"])
    text_box(s, X0, 1500000, W0, 500000, [("$a_i$を0→1にする場合", 24)])
    text_box(s, X0 + 2000000, 1950000, 8000000, 600000,
             ["$\\Delta_i=\\|\\mathbf{v}_i\\|_2^2-2\\mathbf{r}^{\\top}\\mathbf{v}_i+\\lambda$"], size=28,
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    eq_number(s, 1950000, 600000, "(3)")
    text_box(s, X0, 2600000, W0, 500000, [("$a_i$を1→0にする場合", 24)])
    text_box(s, X0 + 2000000, 3050000, 8000000, 600000,
             ["$\\Delta_i=\\|\\mathbf{v}_i\\|_2^2+2\\mathbf{r}^{\\top}\\mathbf{v}_i-\\lambda$"], size=28,
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    eq_number(s, 3050000, 600000, "(4)")
    text_box(s, X0, 3900000, W0, 2400000, [
        "・$\\Delta_i<0$ なら $a_i$ を反転し，残差 $\\mathbf{r}$ を更新",
        "・$i=1,\\ldots,128$ を順に走査し，反転が無くなるまで繰り返す",
        "・画像を送るときも，$\\mathbf{V}$ を固定して同じBCDで $\\mathbf{a}$ を求める"])


def slide_setup(prs, n):
    """実験条件．"""
    s = new_slide(prs, "実験条件", notes=(
        "データは DIV2K です．ネットワークは 3 層の畳み込みの Encoder と 3 層の転置畳み込みの Decoder からなる"
        "シンプルな Autoencoder で，通常 AE と二値 CAE は出力層だけが異なります．"
        "BP-AE は通常 AE の Encoder と Decoder を固定して使います．二値 CAE と BP-AE はどちらも 2 bpp です．"))
    params = n["cfg"]["num_parameters"]
    table(s, X0, Y0 + 50000, W0, [
        ["項目", "設定"],
        ["データ", "学習：DIV2K Train 800枚（128×128パッチ），評価：DIV2K Validation 100枚"],
        ["ネットワーク", f"3層の畳み込みEncoder，3層の転置畳み込みDecoder（{params:,}パラメータ）"],
        ["比較手法", "通常AE（実数の潜在表現），二値CAE（Sigmoid→閾値0.5，STE），BP-AE"],
        ["ビットレート", "二値CAEとBP-AE：2 bpp（128 bit / 8×8画素）"],
        ["NNの学習", "Adam（学習率 $10^{-4}$），100エポック，seed 0"],
        ["BP-AE", "学習特徴量 $N=$100,000本，$\\tilde{D}=128$，最大100反復"],
        ["罰則の係数", "$\\lambda=\\lambda' s$，$\\lambda'\\in\\{0,0.001,0.01,0.1\\}$（$s$：特徴量の二乗ノルムの平均）"],
        ["評価指標", "PSNR，SSIM，MS-SSIM，スパース率（0の割合）"]],
        col_w=[1.4, 6], size=20, row_h=560000, left_cols=(0, 1))


def slide_prelim(prs, n):
    """予備実験：初期値．"""
    p = n["prelim"]
    s = new_slide(prs, "予備実験：Vの初期値で使うパターン数が変わる", notes=(
        "交互最適化は出発点によって結果が変わるため，予備実験で V の初期値の大きさを比べました．"
        "学習特徴量をそのまま使うと，128 個のパターンのうち 36 個しか使われませんでした．"
        "2/128 倍は λ' = 0 で最も良いのですが，λ' = 0.1 では 1 個のパターンに縮退しました．"
        "そこで，全ての λ で縮退しない 1/8 倍を主条件，2/128 倍を補助条件としました．"
        "どちらも評価画像を見る前に，学習データの held-out だけで決めています．"))

    def err(name, lp):
        return f"{p[name][lp]['heldout']['rel_err']:.4f}" if lp in p[name] else "—"
    rows = [["Vの初期値", "λ'=0 の誤差", "使われたパターン", "λ'=0.1 の誤差"],
            ["学習特徴量 ×1", err("v1_bern", 0.0), f"{p['v1_bern'][0.0]['used_patterns']} / 128", err("v1_bern", 0.1)],
            ["×1/8（主条件）", err("v0.125_bern", 0.0), f"{p['v0.125_bern'][0.0]['used_patterns']} / 128",
             err("v0.125_bern", 0.1)],
            ["×2/128（補助条件）", f"**{err('v0.0156_bern', 0.0)}**", f"{p['v0.0156_bern'][0.0]['used_patterns']} / 128",
             f"**{err('v0.0156_bern', 0.1)}**（縮退）"]]
    table(s, X0, Y0 + 50000, W0, rows, col_w=[2.3, 1.7, 2.0, 2.2], size=20, row_h=520000)
    text_box(s, X0, 3050000, W0, 600000,
             [("誤差：学習に用いない特徴量（held-out）での $\\|\\mathbf{Z}-\\mathbf{V}\\mathbf{A}\\|_F^2/\\|\\mathbf{Z}\\|_F^2$"
               "（$N=$10,000の予備実験）", 20)])
    text_box(s, X0, 3700000, W0, 2600000, [
        "・初期値が大きいと，多くのパターンが使われずに残る",
        "・全てのλ'で縮退しない **×1/8** を主条件とした",
        "・λ'=0で最良の **×2/128** を補助条件として評価",
        ("　（どちらも評価画像を見る前に，学習データのみで決定）", 24)])


def slide_exp1(prs, n):
    """実験1．"""
    lam = n["lambda"]
    s = new_slide(prs, "実験1：λが大きいとスパースだが画質は低下", notes=(
        "主条件で λ' を 0 から 0.1 まで変えました．左がスパース率，右が PSNR です．"
        f"λ' を大きくすると，評価画像でのスパース率は {lam['0']['sparsity_valid']:.2f} から {lam['0.1']['sparsity_valid']:.2f} に上がりますが，"
        f"PSNR は {lam['0']['psnr']:.1f} dB から {lam['0.1']['psnr']:.1f} dB に下がりました．"
        "今回は符号を固定長で送るので，スパースになっても送信するビット数は減りません．"))
    picture(s, FIG / "fig_lambda.png", X0 + 300000, Y0 + 20000, w=11300000)
    text_box(s, X0, 5250000, W0, 1100000, [
        (f"・λ'=0→0.1：スパース率 {lam['0']['sparsity_valid']:.2f}→{lam['0.1']['sparsity_valid']:.2f}，"
         f"PSNR {lam['0']['psnr']:.1f}→**{lam['0.1']['psnr']:.1f} dB**", 24),
        ("・符号は固定長なので，スパースになっても送信ビット数（2 bpp）は減らない", 24)])


def slide_exp23(prs, n):
    """実験2・3．"""
    pr, ev = n["paired"], n["eval"]
    s = new_slide(prs, "実験2・3：補助条件は二値CAEを上回った", notes=(
        "左は 100 枚の平均の PSNR，右は二値 CAE との差を画像ごとに示したものです．"
        f"主条件の BP-AE は二値 CAE より {abs(pr['bp_main_lam0']['mean']):.2f} dB 低く，"
        f"補助条件は {pr['bp_main_v0.0156_lam0']['mean']:.2f} dB 高く，100 枚全てで上回りました．"
        f"通常 AE との差は {ev['bp_main_v0.0156_lam0']['psnr'] - ev['ae']['psnr']:.2f} dB です．"))
    picture(s, FIG / "fig_methods.png", X0 + 300000, Y0 + 20000, w=11300000)
    text_box(s, X0, 5400000, W0, 1000000, [
        (f"・主条件：二値CAEより {pr['bp_main_lam0']['mean']:+.2f} dB（100枚中{pr['bp_main_lam0']['wins']}枚で上回る）", 24),
        (f"・補助条件：**{pr['bp_main_v0.0156_lam0']['mean']:+.2f} dB**（100枚全てで上回る），"
         f"通常AEとの差は {ev['bp_main_v0.0156_lam0']['psnr'] - ev['ae']['psnr']:+.2f} dB", 24)])


def slide_images(prs, n):
    """復元画像の比較．"""
    s = new_slide(prs, "主条件のBP-AEは平坦部でブロック状に歪む", notes=(
        "評価の前に原画像の特徴量だけで選んだ代表画像の拡大です．上は平坦な画像，下は典型的な画像です．"
        "主条件の BP-AE は，平坦な部分で 8 × 8 画素のブロック状の歪みが目立ちます．"
        "補助条件の BP-AE は通常 AE に近い見た目です．数値は画像全体の PSNR です．"))
    cols = [("原画像", "original"), ("通常AE", "ae"), ("二値CAE", "cae"), ("BP-AE\n主条件", "bp_main_lam0"),
            ("BP-AE\n補助条件", "bp_main_v0.0156_lam0")]
    size, gap, lab_w = 1800000, 160000, 1150000
    x_start = X0 + lab_w + 300000
    for j, (lab, _) in enumerate(cols):
        text_box(s, x_start + j * (size + gap), Y0 - 40000, size, 620000, [(t, 20) for t in lab.split("\n")],
                 align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.BOTTOM, space_after=0)
    rows = [("0844.png", "平坦"), ("0839.png", "典型")]
    for i, (img, kind) in enumerate(rows):
        y = Y0 + 600000 + i * (size + 330000)
        text_box(s, X0, y + size // 2 - 400000, lab_w + 250000, 800000, [(img[:-4], 20), (f"（{kind}）", 20)],
                 align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        for j, (_, key) in enumerate(cols):
            x = x_start + j * (size + gap)
            picture(s, FIG / f"crop_{img[:-4]}_{key}.png", x, y, w=size, h=size)
            if key != "original":
                v = n["eval"][key]["per_image_psnr"][img]
                text_box(s, x, y + size, size, 300000, [(f"{v:.2f} dB", 20)], align=PP_ALIGN.CENTER)
    text_box(s, X0, 6080000, W0, 300000, [("拡大：256×256画素．代表画像は評価前に原画像の特徴量で選定．数値は画像全体のPSNR", 20)])


def slide_discussion(prs, n):
    """考察（初期値の違い）．"""
    ev = n["eval"]
    s = new_slide(prs, "考察：初期値で使うパターンの数が変わる", notes=(
        f"主条件では 1 位置あたり約 {ev['bp_main_lam0']['patterns_per_position']:.0f} 個のパターンを使い，"
        f"補助条件では約 {ev['bp_main_v0.0156_lam0']['patterns_per_position']:.0f} 個を使っていました．"
        "初期値が大きいと，大きなパターンを少しだけ組み合わせる解に落ち着きます．"
        "一度使われなくなったパターンは零ベクトルになり，二度と使われません．"
        "全ての λ で良い初期値は一つに決まりませんでした．"))
    bw, bh, by = 5850000, 3700000, Y0 + 50000
    rect(s, X0, by, bw, bh, [("主条件（×1/8）", 28), "",
                             (f"・1位置で約{ev['bp_main_lam0']['patterns_per_position']:.0f}個のパターン", 24, "left"),
                             ("・大きなパターンを少数組み合わせる", 24, "left"),
                             ("・使われないパターンは零ベクトルに", 24, "left"),
                             ("　なり，再び使われない", 24, "left")], size=24)
    rect(s, X0 + bw + 240000, by, bw, bh, [("補助条件（×2/128）", 28), "",
                                           (f"・1位置で約{ev['bp_main_v0.0156_lam0']['patterns_per_position']:.0f}個のパターン", 24, "left"),
                                           ("・小さなパターンを多数組み合わせる", 24, "left"),
                                           ("・128個全てのパターンを使う", 24, "left"), ("", 24, "left")], size=24)
    text_box(s, X0, 4700000, W0, 1600000, [
        "・λ'=0.1では，×2/128の初期値は1個のパターンに縮退",
        "　→ 全てのλで良い初期値は**1つに決まらなかった**"])


def slide_issues(prs, n):
    """課題．"""
    t = n["timing"]
    bcd = [t[k]["bcd"] for k in t if k.startswith("bp_")]
    ratio = [b / t["ae"]["encode"] for b in bcd]
    s = new_slide(prs, "課題：符号化時間と結果の確からしさ", notes=(
        f"BCD による符号化は 1 枚あたり {min(bcd):.2f} から {max(bcd):.2f} 秒かかり，Encoder の約 300 倍でした．"
        "128 個の座標を順番に更新するため，GPU でも並列化しにくいためです．"
        "また，通常 AE と二値 CAE は 100 エポックで収束しておらず，seed も一つだけなので，差が再現するかは未確認です．"))
    text_box(s, X0, Y0, W0, H0, [
        f"・BCDによる符号化は1枚 {min(bcd):.2f}〜{max(bcd):.2f} s",
        (f"　Encoder（{t['ae']['encode']:.3f} s）の約{round(min(ratio), -1):.0f}〜{round(max(ratio), -1):.0f}倍．"
         "復号時間は3手法で同程度", 24),
        ("　→ 128個の座標を順番に更新するため並列化しにくい", 24),
        "・通常AEと二値CAEは100エポックで**未収束**",
        ("　学習率が一度も下がらず，検証PSNRが上昇し続けていた", 24),
        "・seedは1つのみ",
        ("　→ 補助条件の二値CAEに対する優位が再現するかは未確認", 24),
        "・固定長の符号では，スパース性はビットレートの削減にならない"])


def slide_summary(prs):
    """まとめ．"""
    s = new_slide(prs, "まとめ", notes=(
        "BP-AE を実装し，DIV2K で実現性を検証しました．λ を大きくするとスパースになりますが画質が下がりました．"
        "初期値を調整した BP-AE は，同じ 2 bpp の二値 CAE を 1.02 dB 上回りましたが，結果は初期値に強く依存しています．"
        "今後は初期化の方法を確立し，学習の延長と複数 seed での再現性を確認します．"))
    text_box(s, X0, Y0, W0, H0, [
        "・BP-AEを実装し，DIV2Kで実現性を検証",
        "・λを大きくするとスパースになるが，画質は低下",
        "・初期値を調整したBP-AEは，2 bppの二値CAEを **+1.02 dB** 上回った",
        "・ただし，結果はVの初期値に強く依存",
        "",
        "今後",
        "・λごとの初期化，使われないパターンの再初期化",
        "・学習の延長と複数seedでの再現性の確認",
        "・Decoderの再学習，ビット反転への耐性の検証"])


def slide_appendix_curves(prs, n):
    """付録：学習曲線．"""
    c = n["curves"]
    s = new_slide(prs, "付録：通常AEと二値CAEは未収束")
    picture(s, FIG / "fig_curves.png", X0, Y0 + 50000, h=4000000)
    text_box(s, 7050000, Y0 + 300000, 5000000, 4500000, [
        ("・100エポック目の検証PSNR", 24),
        (f"　通常AE：{c['ae']['val_psnr_last']:.2f} dB", 24),
        (f"　二値CAE：{c['cae']['val_psnr_last']:.2f} dB", 24),
        ("・学習率は$10^{-4}$のまま", 24),
        ("　一度も下がらなかった", 24),
        ("・1エポックは25ステップ", 24),
        ("　（合計2,500回の更新）", 24)])


def slide_appendix_error(prs, n):
    """付録：特徴量の平均成分と誤差の指標．"""
    st, ef = n["stats"]["train_100000"], n["evalfull"]
    frac = sum(v * v for v in st["channel_mean"]) / st["sqnorm_mean"]
    s = new_slide(prs, f"付録：特徴量の{frac * 100:.0f}%は平均成分")
    text_box(s, X0, Y0, W0, 1200000, [
        ("・$\\|\\mathbf{Z}\\|_F^2$で割った相対誤差は小さく見える", 24),
        ("　→ 平均を除いた成分で割った誤差（中心化）も示す", 24)])
    table(s, X0, 2100000, W0, [
        ["条件（評価画像）", "相対誤差", "中心化した相対誤差", "PSNR [dB]"],
        ["BP-AE 主条件 λ'=0", f"{ef['bp_main_lam0']['latent_rel_err_total']:.4f}",
         f"{ef['bp_main_lam0']['latent_rel_err_centered']:.3f}", f"{ef['bp_main_lam0']['psnr']:.2f}"],
        ["BP-AE 主条件 λ'=0.1", f"{ef['bp_main_lam0.1']['latent_rel_err_total']:.4f}",
         f"{ef['bp_main_lam0.1']['latent_rel_err_centered']:.3f}", f"{ef['bp_main_lam0.1']['psnr']:.2f}"],
        ["BP-AE 補助条件 λ'=0", f"{ef['bp_main_v0.0156_lam0']['latent_rel_err_total']:.4f}",
         f"{ef['bp_main_v0.0156_lam0']['latent_rel_err_centered']:.3f}", f"{ef['bp_main_v0.0156_lam0']['psnr']:.2f}"]],
        col_w=[3, 1.6, 2.2, 1.4], size=20, row_h=520000)
    m = n["main"][0.1]
    text_box(s, X0, 4400000, W0, 1900000, [
        ("・λ'=0.1の中心化した誤差は1を超え，平均ベクトルで置き換えるより悪い", 24),
        (f"　1の割合：学習時 {m['train']['ones_ratio']:.3f}，学習に用いない特徴量の推論時 {m['heldout']['ones_ratio']:.3f}", 24),
        ("　→ 推論時のBCDが学習時と異なる局所解に陥っている", 24)])


def slide_appendix_time(prs, n):
    """付録：計算時間と規模．"""
    t = n["timing"]
    s = new_slide(prs, "付録：計算時間とモデルの規模")
    table(s, X0, Y0 + 50000, W0, [
        ["条件", "符号化 [s]", "うちBCD [s]", "復号 [s]"],
        ["通常AE", f"{t['ae']['encode']:.4f}", "—", f"{t['ae']['decode']:.4f}"],
        ["二値CAE", f"{t['cae']['encode']:.4f}", "—", f"{t['cae']['decode']:.4f}"],
        ["BP-AE 主条件 λ'=0", f"{t['bp_main_lam0']['encoder'] + t['bp_main_lam0']['bcd']:.3f}",
         f"{t['bp_main_lam0']['bcd']:.3f}", f"{t['bp_main_lam0']['decode']:.4f}"],
        ["BP-AE 補助条件 λ'=0", f"{t['bp_main_v0.0156_lam0']['encoder'] + t['bp_main_v0.0156_lam0']['bcd']:.3f}",
         f"{t['bp_main_v0.0156_lam0']['bcd']:.3f}", f"{t['bp_main_v0.0156_lam0']['decode']:.4f}"]],
        col_w=[3, 1.6, 1.6, 1.6], size=20, row_h=520000)
    text_box(s, X0, 3650000, W0, 2700000, [
        ("・画像0801（2040×1356画素），RTX 3090", 24),
        ("　GPUを温めた状態で同じ画像を繰り返し処理したときの中央値", 24),
        (f"・NNのパラメータ数：{n['cfg']['num_parameters']:,}（通常AEと二値CAEで同じ）", 24),
        ("・パターン $\\mathbf{V}$：128×128 = 16,384要素（float32で64 KiB）", 24)])


def main():
    """スライドを作って保存する．"""
    n = load_numbers()
    prs = Presentation(str(TEMPLATE))
    remove_template_slides(prs)
    slide_title(prs)
    slide_background(prs)
    slide_objective(prs)
    slide_method(prs)
    slide_training(prs)
    slide_bcd(prs)
    slide_setup(prs, n)
    slide_prelim(prs, n)
    slide_exp1(prs, n)
    slide_exp23(prs, n)
    slide_images(prs, n)
    slide_discussion(prs, n)
    slide_issues(prs, n)
    slide_summary(prs)
    slide_appendix_curves(prs, n)
    slide_appendix_error(prs, n)
    slide_appendix_time(prs, n)
    prs.save(str(OUT_PPTX))
    print(f"[slides] {OUT_PPTX}（{len(prs.slides)} 枚）")


if __name__ == "__main__":
    main()
