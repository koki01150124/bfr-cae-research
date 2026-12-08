"""VP-CAE の手法の説明を「学習時の流れ」と「推論時の流れ」で構成したスライドを作る．

発表スライド(12/03 版)の 401・402 枚目(手法の考え方と数値例)の後に入れることを想定した 6 枚である．
1. 全体の流れ(上段: 学習時，下段: 推論時)
2. 学習時①②: AE の学習と特徴量の抽出
3. 学習時③: V と A の交互最適化(目的関数，λ，初期化を含む)
4. BCD: Δ の式と手順
5. BCD の計算例(build_bcd_supplement_slides.py の slide_example を利用)
6. 推論時: V を固定した BCD で a を求めて送る
表記は発表スライドに合わせ，コロンは半角の「: 」，括弧は半角とする．

実行例(python-pptx は pptx-render の仮想環境にある):
    .ai/pptx-render/.venv_render/bin/python programs/slides/build_vpcae_method_slides.py
"""

import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Emu, Pt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_bp_ae_slides import (BLACK, MSO_ANCHOR, PP_ALIGN, TEMPLATE, W0, X0, Y0, algorithm_table,  # noqa: E402
                                arrow, new_slide, rect, remove_template_slides, text_box)
from build_bcd_supplement_slides import slide_example  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT_PPTX = ROOT / "slides" / "20261203_vpcae" / "slides_vpcae_method_20261203.pptx"
LIGHT = RGBColor(0xDD, 0xEB, 0xF7)  # 共有する V の強調(薄い青)
GAP = 420000  # 図の要素の間(矢印)の長さ [EMU]


def trapezoid(slide, x, y, w, h, label, encoder=True):
    """Encoder(右すぼまり)または Decoder(左すぼまり)の台形を置き，中央に文字を書く．

    Args:
        slide: スライド．
        x, y, w, h (int): 見た目の位置と大きさ(EMU)．
        label (str): 中央の文字(例: e，d)．
        encoder (bool): True なら右すぼまり，False なら左すぼまり．
    """
    cx, cy = x + w // 2, y + h // 2
    shp = slide.shapes.add_shape(MSO_SHAPE.TRAPEZOID, Emu(cx - h // 2), Emu(cy - w // 2), Emu(h), Emu(w))
    shp.rotation = 90 if encoder else 270  # 台形の狭い辺(上辺)を右または左に向ける
    shp.fill.solid()
    shp.fill.fore_color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    shp.line.color.rgb = BLACK
    shp.line.width = Pt(1.25)
    shp.shadow.inherit = False
    text_box(slide, x, y, w, h, [label], size=28, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)


def flow(slide, y, h, items, x_start=X0):
    """要素を左から右へ矢印でつないだ流れ図を置く．

    Args:
        slide: スライド．
        y, h (int): 図の上端と高さ(EMU)．
        items (list[tuple]): (種類, 文字, 幅)．種類は "text"(枠なし)，"box"(四角)，"shared"(強調した四角)，
            "enc"，"dec"(台形)．文字は改行を含めてよい．
        x_start (int): 左端(EMU)．
    Returns:
        dict[str, tuple[int, int, int, int]]: 文字(1 行目)をキーとする各要素の (x, y, w, h)．
    """
    pos, x = {}, x_start
    for k, (kind, label, w) in enumerate(items):
        lines = label.split("\n")
        if kind == "text":
            text_box(slide, x, y, w, h, lines, size=28, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        elif kind in ("enc", "dec"):
            trapezoid(slide, x, y, w, h, label, encoder=kind == "enc")
        else:
            rect(slide, x, y, w, h, [(ln, 24) for ln in lines], rounded=False,
                 fill=LIGHT if kind == "shared" else None)
        pos[lines[0]] = (x, y, w, h)
        if k < len(items) - 1:
            arrow(slide, x + w + 40000, y + h // 2, x + w + GAP - 40000, y + h // 2)
        x += w + GAP
    return pos


INFER_ITEMS = [("text", "$\\mathbf{X}$", 450000), ("enc", "e", 800000), ("text", "$\\mathbf{z}$", 450000),
               ("box", "符号探索\n(BCD)", 1700000), ("text", "$\\mathbf{a}$", 450000), ("box", "通信路", 1250000),
               ("box", "$\\mathbf{V}\\mathbf{a}$", 1000000), ("dec", "d", 800000), ("text", "$\\hat{\\mathbf{X}}$", 450000)]


def slide_overview(prs):
    """1 枚目: 全体の流れ(学習時と推論時)．"""
    s = new_slide(prs, "全体の流れ: 学習でVを作り，推論でaを送る", notes=(
        "VP-CAE は，学習時と推論時の 2 段階に分かれます．"
        "学習時は，まず通常の AE を学習し，その Encoder で学習画像の特徴量を取り出して，ベクトルパターン V を学習します．"
        "V は送信側と受信側で事前に共有しておきます．"
        "推論時は，入力画像の特徴量 z に対して，V を固定した BCD で二値符号 a を探し，a だけを送ります．"
        "受信側では Va で特徴量を復元し，Decoder で画像に戻します．"))
    text_box(s, X0, Y0, 4000000, 450000, [("学習時(事前に1回)", 24)])
    train = [("box", "① 通常AEを学習\n(画像のMSE)", 2500000), ("box", "② 学習画像から\n特徴量$\\mathbf{Z}$を抽出", 2500000),
             ("box", "③ 交互最適化で\n$\\mathbf{V}$と$\\mathbf{A}$を学習", 2500000),
             ("shared", "学習した\n$\\mathbf{V}$", 2500000)]
    p1 = flow(s, Y0 + 480000, 900000, train, x_start=X0 + 60000)
    text_box(s, X0, 2950000, 4000000, 450000, [("推論時(画像ごと)", 24)])
    p2 = flow(s, 3500000, 900000, INFER_ITEMS, x_start=X0 + 60000)
    vx, vy, vw, vh = p1["学習した"]
    for key in ("符号探索", "$\\mathbf{V}\\mathbf{a}$"):
        bx, by, bw, _ = p2[key]
        arrow(s, vx + vw // 2, vy + vh + 30000, bx + bw // 2, by - 30000)
    text_box(s, 9300000, 2500000, 2750000, 450000, [("送受信側で共有", 24)], align=PP_ALIGN.RIGHT)
    text_box(s, X0, 4700000, W0, 1600000, [
        "・送信するのは二値符号$\\mathbf{a}$のみ(128 bit / 8×8画素 = 2 bpp)",
        "・$\\mathbf{V}$は学習時に作り，送受信側で事前に共有"], space_after=6)


def slide_train_features(prs):
    """2 枚目: 学習時①② AE の学習と特徴量の抽出．"""
    s = new_slide(prs, "学習時①②: AEを学習し，特徴量を抽出", notes=(
        "まず，通常の AE を画像の MSE で学習し，Encoder と Decoder を固定します．"
        "Encoder の出力は 128 チャネルで，縦横が 8 分の 1 になります．"
        "この出力の各位置にある 128 次元のベクトルを 1 本の特徴量 z とします．z 1 本は画像の 8×8 画素に対応します．"
        "学習画像から取り出した z を並べたものが特徴量行列 Z で，V の学習には 10 万本を使いました．"))
    text_box(s, X0, Y0, W0, 500000, ["① 通常AE(Encoderの出力層は恒等写像)を学習し，固定"])
    text_box(s, X0 + 1500000, Y0 + 520000, 9000000, 650000,
             ["$\\underset{e,d}{\\min}\\ \\|d(e(\\mathbf{X}))-\\mathbf{X}\\|_2^2$"],
             size=28, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    text_box(s, X0, Y0 + 1200000, W0, 450000, [("※ $\\mathbf{X}$: 学習画像，$e$: Encoder，$d$: Decoder", 24)])
    text_box(s, X0, 2600000, W0, 500000, ["② Encoderの出力の各位置の128次元ベクトルを特徴量$\\mathbf{z}$とする"])
    y, h = 3250000, 950000
    flow(s, y, h, [("box", "画像\n128×128画素", 2300000), ("enc", "e", 800000),
                   ("box", "Encoderの出力\n128ch × 16 × 16", 2700000),
                   ("shared", "各位置の$\\mathbf{z}\\in\\mathbb{R}^{128}$\n(8×8画素に対応)", 3100000)],
         x_start=X0 + 300000)
    text_box(s, X0, 4450000, W0, 1900000, [
        "・学習画像の$\\mathbf{z}$を並べて$\\mathbf{Z}=[\\mathbf{z}_1,\\ldots,\\mathbf{z}_N]\\in\\mathbb{R}^{D\\times N}$",
        ("　$D=128$，$N=$100,000(DIV2K Train 0001〜0700から抽出)", 24)], space_after=6)


def slide_train_patterns(prs):
    """3 枚目: 学習時③ V と A の交互最適化．"""
    s = new_slide(prs, "学習時③: VとAを交互最適化で学習", notes=(
        "次に，特徴量行列 Z をベクトルパターン V とフラグ A の積で近似します．"
        "第 2 項は 1 の数に対する罰則で，λ を大きくすると使うパターンが減り，フラグがスパースになります．"
        "A を固定すると V は最小二乗で解析的に求まります．A は二値なので，V を固定して BCD で更新します．"
        "V の初期値は，学習特徴量から 128 本を選んで定数 c 倍したものです．これを 100 回繰り返します．"))
    text_box(s, X0 + 1500000, Y0 + 30000, 9000000, 650000,
             ["$\\underset{\\mathbf{V},\\mathbf{A}}{\\min}\\ \\|\\mathbf{Z}-\\mathbf{V}\\mathbf{A}\\|_F^2+\\lambda\\|\\mathbf{A}\\|_1$"],
             size=28, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    text_box(s, X0, Y0 + 720000, W0, 900000, [
        ("※ $\\mathbf{V}\\in\\mathbb{R}^{D\\times\\tilde{D}}$: ベクトルパターン，"
         "$\\mathbf{A}\\in\\{0,1\\}^{\\tilde{D}\\times N}$: フラグ，$\\tilde{D}=128$", 24),
        ("　 $\\lambda$: 1の数に対する罰則の係数(大きいほど使うパターンが減る)", 24)], space_after=2)
    algorithm_table(s, X0, 2550000, 7700000, [
        ["Alg. 交互最適化"],
        ["Req. $\\mathbf{Z}$；特徴量，$\\lambda$；罰則の係数，$c$；初期値の倍率"],
        ["Init. $\\mathbf{V}$: $\\mathbf{Z}$から128本をランダムに選び$c$倍",
         "　　 $\\mathbf{A}$: 各要素を確率0.5で1"],
        ["For $t=1,\\ldots,T$ Do",
         "　　$\\mathbf{A}\\leftarrow\\mathrm{BCD}(\\mathbf{Z},\\mathbf{V},\\mathbf{A})$",
         "　　$\\mathbf{V}\\leftarrow\\mathbf{Z}\\mathbf{A}^{\\top}(\\mathbf{A}\\mathbf{A}^{\\top})^{+}$"],
        ["Ret. $\\mathbf{V}$"]], size=20, row_h=360000)
    text_box(s, 8000000, 2600000, 4050000, 3700000, [
        ("・$\\mathbf{V}$の更新", 24),
        ("　最小二乗で解析的に", 24),
        ("　求まる", 24),
        ("・$\\mathbf{A}$の更新", 24),
        ("　二値なのでBCD", 24),
        ("・$T=100$，", 24),
        ("　$c=1/8$または$2/128$", 24)], space_after=2)


def slide_bcd(prs):
    """4 枚目: BCD の式と手順．"""
    s = new_slide(prs, "BCD: 目的関数が下がるビットだけを反転", notes=(
        "BCD では，残差 r を保持しながら，ビットを 1 つずつ反転したときの目的関数の変化量 Δ を計算します．"
        "Δ が負，つまり目的関数が下がる場合だけ反転し，残差を更新します．"
        "128 ビットを順に調べ，反転が起きなくなるまで繰り返します．"
        "学習時は全ての特徴量について，推論時は入力画像の各位置について，同じ処理を行います．"))
    text_box(s, X0, Y0, W0, 500000, ["残差$\\mathbf{r}=\\mathbf{z}-\\mathbf{V}\\mathbf{a}$を保持し，"
                                     "反転による目的関数の変化量$\\Delta_i$を計算"])
    text_box(s, X0, 1450000, W0, 450000, [("$a_i$を0→1にする場合", 24)])
    text_box(s, X0 + 1500000, 1850000, 9000000, 600000,
             ["$\\Delta_i=\\|\\mathbf{v}_i\\|_2^2-2\\mathbf{r}^{\\top}\\mathbf{v}_i+\\lambda$"],
             size=28, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    text_box(s, X0, 2500000, W0, 450000, [("$a_i$を1→0にする場合", 24)])
    text_box(s, X0 + 1500000, 2900000, 9000000, 600000,
             ["$\\Delta_i=\\|\\mathbf{v}_i\\|_2^2+2\\mathbf{r}^{\\top}\\mathbf{v}_i-\\lambda$"],
             size=28, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    text_box(s, X0, 3750000, W0, 2600000, [
        "・$\\Delta_i<0$のときだけ$a_i$を反転し，$\\mathbf{r}$を更新",
        "・$i=1,\\ldots,128$を順に調べ，反転が無くなるまで繰り返す",
        ("　(最大100周．推論時は平均10〜14周で収束)", 24),
        "・学習時は全ての特徴量，推論時は入力画像の各位置で同じ処理"], space_after=6)


def slide_inference(prs):
    """6 枚目: 推論時の流れ．"""
    s = new_slide(prs, "推論時: Vを固定したBCDで符号aを求めて送る", notes=(
        "推論時は，入力画像を Encoder に通し，各位置の特徴量 z を求めます．"
        "学習した V を固定し，BCD で二値符号 a を求めます．λ は学習時と同じ値です．"
        "送信するのは a だけで，1 位置あたり 128 ビット，つまり 2 bpp です．"
        "受信側では，共有している V を用いて Va を計算し，Decoder で画像を復元します．"))
    pos = flow(s, Y0 + 150000, 900000, INFER_ITEMS, x_start=X0 + 60000)
    bx, by, bw, bh = pos["符号探索"]
    vx, vy, vw, vh = pos["$\\mathbf{V}\\mathbf{a}$"]
    cx, cy = (bx + bw // 2 + vx + vw // 2) // 2 - 1000000, by + bh + 300000
    rect(s, cx, cy, 2000000, 520000, [("学習した$\\mathbf{V}$", 24)], rounded=False, fill=LIGHT)
    arrow(s, cx + 1000000, cy - 30000, bx + bw // 2, by + bh + 30000)
    arrow(s, cx + 1000000, cy - 30000, vx + vw // 2, vy + vh + 30000)
    text_box(s, X0, 2900000, W0, 3450000, [
        "1. Encoderで入力画像の各位置の特徴量$\\mathbf{z}$を求める",
        "2. $\\mathbf{V}$を固定し，BCDで二値符号$\\mathbf{a}$を求める",
        ("　($\\lambda$は学習時と同じ，$\\mathbf{a}$の初期値は各要素を確率0.5で1)", 24),
        "3. $\\mathbf{a}$のみを送信(128 bit / 8×8画素 = 2 bpp)",
        "4. 受信側で$\\tilde{\\mathbf{z}}=\\mathbf{V}\\mathbf{a}$を計算し，Decoderで画像を復元"], space_after=6)


def main():
    """スライドを作って保存する．"""
    prs = Presentation(str(TEMPLATE))
    remove_template_slides(prs)
    slide_overview(prs)
    slide_train_features(prs)
    slide_train_patterns(prs)
    slide_bcd(prs)
    slide_example(prs, title="BCDの計算例: 符号101が求まる", example_ref="前出",
                  formula_ref="前スライドの式")
    slide_inference(prs)
    prs.save(str(OUT_PPTX))
    print(f"[slides] {OUT_PPTX}({len(prs.slides)} 枚)")


if __name__ == "__main__":
    main()
