"""VP-CAE の発表スライド(12/03 版)の全体を作る．

ユーザーの発表スライド(399〜412 枚目)の内容をもとに，次の点を反映して作り直す．
・記号を統一する(z: 実数の特徴量，a: 二値のフラグ)．
・手法を「全体の流れ → 学習時 → BCD → 推論時」の順に説明する(build_vpcae_method_slides.py の関数を利用)．
・エントロピー符号化ありの CAE と比べたときの利点と欠点のスライドを加える(定性的な比較)．
・問題点，実験条件，結果に数値と注釈を加える(bpp の対象，使用パターン数の定義，図の条件)．
・補足として BCD の局所解と V の初期化のスライドを付ける(build_bcd_supplement_slides.py の関数を利用)．
表記はユーザーのスライドに合わせ，コロンは半角の「: 」，括弧は半角とする．数値は結果ファイルから読み込む．

実行例(図は先に make_bp_ae_figures.py で作る):
    .venv_pytorch/bin/python programs/slides/make_bp_ae_figures.py --method-name VP-CAE \
        --out-dir outputs/ex002_div2k_ae_binary_pattern/figures/slides_20261203 --lambda-only-method --init-labels
    .ai/pptx-render/.venv_render/bin/python programs/slides/build_vpcae_full_slides.py
"""

import json
import sys
from pathlib import Path

from pptx import Presentation
from pptx.enum.shapes import PP_PLACEHOLDER
from pptx.util import Pt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_bp_ae_slides import (EXP, MSO_ANCHOR, PP_ALIGN, TEMPLATE, W0, X0, Y0, add_slide_number,  # noqa: E402
                                load_numbers, new_slide, picture, remove_template_slides, table, text_box)
from build_bcd_supplement_slides import slide_example, slide_local, slide_v_init, slide_v_scale  # noqa: E402
from build_vpcae_method_slides import (flow, slide_bcd, slide_inference, slide_overview,  # noqa: E402
                                       slide_train_features, slide_train_patterns)

ROOT = Path(__file__).resolve().parents[2]
FIG = EXP / "figures" / "slides_20261203"
OUT_PPTX = ROOT / "slides" / "20261203_vpcae" / "slides_vpcae_20261203.pptx"
AUTHOR = "渡邉光喜"


def bmat(vals):
    """数値のリストを LaTeX の列ベクトル(bmatrix)にする．

    Args:
        vals (list[float]): 要素．
    Returns:
        str: LaTeX の文字列．
    """
    return "\\begin{bmatrix}" + "\\\\".join(f"{v:g}" for v in vals) + "\\end{bmatrix}"


def slide_title(prs):
    """表紙．"""
    slide = prs.slides.add_slide(prs.slide_layouts[0])
    slide.shapes.title.text = "ベクトルパターンを用いた画像圧縮手法\nVP-CAE(仮)"
    for p in slide.shapes.title.text_frame.paragraphs:
        for r in p.runs:
            r.font.size = Pt(36)
    slide.placeholders[1].text = AUTHOR
    for ph in list(slide.placeholders):
        if ph.placeholder_format.type in (PP_PLACEHOLDER.DATE, PP_PLACEHOLDER.FOOTER):
            ph._element.getparent().remove(ph._element)
    add_slide_number(slide, 1)


def slide_problem(prs, n):
    """現在の BFR-CAE の問題点と研究目的．"""
    m = n["methods"]
    s = new_slide(prs, "現在のBFR-CAEの問題点", notes=(
        "BFR-CAE では，Encoder の出力を 0 と 1 に量子化して送ります．"
        f"同じネットワークで比べると，量子化した二値 CAE の PSNR は {m['cae']['psnr']:.2f} dB で，"
        f"量子化しない通常 AE の {m['ae']['psnr']:.2f} dB より {m['ae']['psnr'] - m['cae']['psnr']:.1f} dB 低くなります．"
        "Decoder への入力を 0 と 1 に制限していることが原因だと考えられます．"
        "そこで，二値の符号から実数の潜在表現を復元する仕組みを導入し，画質の向上を目指します．"))
    text_box(s, X0, Y0, W0, 1350000, [
        "問題点: 復元画像の品質が良くない",
        (f"　同じネットワークで，二値CAE {m['cae']['psnr']:.2f} dB，通常AE(量子化なし) {m['ae']['psnr']:.2f} dB", 24),
        "→ Decoderへの入力を0/1の二値に制限していることが原因と考えられる"], space_after=4)
    flow(s, 2250000, 1000000, [
        ("text", "$\\mathbf{X}$", 400000), ("enc", "e", 750000), ("text", "$\\mathbf{z}$\n[0.4,0.6]", 1500000),
        ("box", "量子化", 1100000), ("text", "$\\mathbf{a}$\n[0,1]", 1100000), ("box", "通信路", 1100000),
        ("text", "$\\hat{\\mathbf{a}}$\n[0,1]", 1100000), ("dec", "d", 750000), ("text", "$\\hat{\\mathbf{X}}$", 400000)],
        x_start=X0 + 100000)
    text_box(s, X0, 3450000, W0, 500000, ["**0/1ではなく，実数の潜在表現をDecoderに入力したい**"], align=PP_ALIGN.CENTER)
    text_box(s, X0, 4150000, W0, 1300000, [
        "研究目的: 二値符号から実数の潜在表現を復元する仕組みを導入し，復元画像の品質向上を目指す"])
    text_box(s, X0, 5850000, W0, 450000, [("PSNRは本実験(DIV2K Validation 100枚の平均)．"
                                           "$\\mathbf{z}$: 実数の特徴量，$\\mathbf{a}$: 二値符号", 20)])


def slide_proposal(prs):
    """提案手法: VP-CAE．"""
    s = new_slide(prs, "提案手法: VP-CAE", notes=(
        "提案手法の VP-CAE では，Encoder が出力する実数の特徴量 z を，複数のベクトルパターンの和で近似します．"
        "どのパターンを使うかを表す 0 と 1 のフラグ a だけを送り，受信側では Va として実数の特徴量を復元します．"
        "z は潜在表現の 1 つの位置，つまり画像の 8×8 画素ごとの 128 次元のベクトルで，パターンも 128 個なので，2 bpp になります．"))
    text_box(s, X0, Y0, W0, 1000000, [
        "Vector Pattern Compressive Autoencoder(VP-CAE)を提案",
        "Encoderが出力する実数の特徴量を，複数のベクトルパターンの和で近似"], space_after=4)
    text_box(s, X0 + 1500000, 1900000, 9000000, 1000000,
             ["$\\mathbf{z}\\approx\\mathbf{V}\\mathbf{a}=\\sum_{i=1}^{\\tilde{D}}a_i\\mathbf{v}_i$"],
             size=32, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    text_box(s, X0, 3000000, W0, 1300000, [
        ("※ $\\mathbf{z}\\in\\mathbb{R}^{D}$: 潜在の1位置(8×8画素)ごとの特徴量", 24),
        ("　 $\\mathbf{v}_i\\in\\mathbb{R}^{D}$: ベクトルパターン，$a_i\\in\\{0,1\\}$: フラグ", 24),
        ("　 $D=128$: 特徴量の次元数，$\\tilde{D}=128$: ベクトルパターンの個数", 24)], space_after=2)
    text_box(s, X0, 4400000, W0, 1900000, [
        "・送信するのはフラグ$\\mathbf{a}$のみ(128 bit / 8×8画素 = 2 bpp)",
        "・受信側で$\\mathbf{V}\\mathbf{a}$を計算し，実数の特徴量としてDecoderに入力"], space_after=6)


def slide_example_vec(prs):
    """ベクトルパターンによる近似の例．"""
    z, vs, a = [0.3, 0.7, 0.7], [[0.2, 0.5, 0.1], [0.4, 0.1, 0.3], [0.1, 0.2, 0.6]], [1, 0, 1]
    s = new_slide(prs, "ベクトルパターンによる近似", notes=(
        "具体例です．3 次元の特徴量 z を，3 つのベクトルパターンの和で近似します．"
        "v1 と v3 を足すと z と一致するので，a1 と a3 を 1，a2 を 0 とします．"
        "送信する符号は 101 の 3 ビットです．"))
    text_box(s, X0, Y0 + 50000, W0, 1100000, [f"例: 特徴量$\\mathbf{{z}}={bmat(z)}$を近似した$\\tilde{{\\mathbf{{z}}}}$を得たい"],
             anchor=MSO_ANCHOR.MIDDLE)
    terms = "+".join(f"{ai}\\cdot{bmat(v)}" for ai, v in zip(a, vs))
    text_box(s, X0, 2050000, W0, 1200000,
             [f"$\\tilde{{\\mathbf{{z}}}}=a_1\\mathbf{{v}}_1+a_2\\mathbf{{v}}_2+a_3\\mathbf{{v}}_3={terms}={bmat(z)}$"],
             size=28, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    text_box(s, X0, 3500000, W0, 2800000, [
        "$a_i=1$: そのベクトルパターンを**使用する**",
        "$a_i=0$: そのベクトルパターンを使用しない",
        "今回の例では，送信する符号は**101**"], space_after=8)


def slide_sparsity(prs):
    """λ とスパース性の関係．"""
    s = new_slide(prs, "λとスパース性の関係", notes=(
        "スパース性は，ベクトルや行列の要素の多くが 0 である性質です．"
        "フラグがスパースになることは，特徴量の復元に使うパターンの数が減ることを意味します．"
        "目的関数の正則化項の係数 λ を大きくすると，1 の数が減ってスパースになります．"
        "スパースな符号はエントロピー符号化で短くできると期待されますが，今回は固定長で送っており，ビット数は減っていません．"))
    text_box(s, X0, Y0, W0, 500000, ["スパース性: ベクトルや行列の要素の多くが0である性質"])
    table(s, X0 + 1300000, 1400000, 9300000, [
        ["スパース性が低い", "[1, **0**, 1, 1, 1, **0**, 1, 1]", "25%が0"],
        ["スパース性が高い", "[**0**, 1, **0**, **0**, 1, **0**, **0**, **0**]", "75%が0"]],
        col_w=[2.2, 3.6, 1.4], size=24, row_h=480000, header=False, left_cols=(0,))
    text_box(s, X0, 2550000, W0, 3800000, [
        "・スパース性を高める = 特徴量の復元に使うパターンの数を減らす",
        "・正則化項$\\lambda\\|\\mathbf{A}\\|_1$の係数$\\lambda$を大きくすると，1の数が減る",
        "・スパースな符号は，エントロピー符号化で短くできる可能性がある",
        ("　(今回は固定長の2 bppで送っており，ビット数は削減していない)", 24)], space_after=8)


def slide_entropy_cae(prs, n):
    """エントロピー符号化ありの CAE との比較(定性的)．"""
    t = n["timing"]
    bcd = t["bp_main_lam0"]["bcd"]
    s = new_slide(prs, "エントロピー符号化ありCAEとの比較", notes=(
        "量子化した潜在表現を，学習した確率モデルで算術符号化する CAE と比べます．"
        "エントロピー符号化は可変長なので，1 ビットの誤りで以降の符号の区切りがずれ，復号が崩れる可能性があります．"
        "VP-CAE は固定長なので，1 ビットの誤りは 1 つの位置で 1 つのパターンを足すか引くかの違いにとどまります．"
        "また，確率モデルが不要で，復号は行列積と Decoder だけで済みます．"
        "一方で，符号量を画像に応じて減らす点と，符号化の速さは，エントロピー符号化ありの CAE が有利です．"
        "これは定性的な比較で，実験による比較は今後の課題です．"))
    text_box(s, X0, Y0, W0, 500000, ["VP-CAEは**固定長**のため，ビット誤りが波及しにくい"])
    table(s, X0, 1400000, W0, [
        ["観点", "エントロピー符号化ありCAE", "VP-CAE"],
        ["符号長", "可変長(画像に応じて変化)", "固定長(2 bpp)"],
        ["ビット誤り", "1 bitの誤りで以降の復号が崩れうる", "**1位置の1パターンの有無に限られる**"],
        ["確率モデル", "送受信側で必要", "**不要**($\\mathbf{V}$を共有するのみ)"],
        ["復号の処理", "確率モデルを用いた逐次的な復号", "$\\mathbf{V}\\mathbf{a}$**の計算とDecoderのみ**"],
        ["符号量", "画像に応じて小さくできる", "固定(スパース化との併用は可能)"],
        ["符号化の時間", "Encoderと算術符号化", f"BCDの反復(約{bcd:.1f} s/枚)"]],
        col_w=[1.5, 3.7, 3.7], size=20, row_h=470000, left_cols=(0, 1, 2))
    text_box(s, X0, 4850000, W0, 1500000, [
        ("・ビット誤りが波及しにくい点は，BFR-CAE(ビット反転耐性)の研究方針と整合", 24),
        ("・符号量の効率と符号化の速さは，エントロピー符号化ありCAEが有利", 24),
        ("※ 定性的な比較であり，実験による比較は今後の課題．赤字はVP-CAEの利点", 20)], space_after=4)


def slide_setup(prs):
    """実験条件．"""
    s = new_slide(prs, "実験条件", notes=(
        "Autoencoder は DIV2K の学習画像 800 枚で学習し，評価は検証画像 100 枚で行いました．"
        "ベクトルパターンの学習には，0001 から 0700 の画像から取り出した特徴量 10 万本を使いました．"
        "2 bpp は二値 CAE と VP-CAE の値で，通常 AE は量子化しないので，画質の上限の目安として示しています．"))
    table(s, X0, Y0 + 30000, W0, [
        ["項目", "設定"],
        ["学習データ", "NN: DIV2K Train 800枚，V: Train 0001〜0700から抽出した特徴量10万本"],
        ["評価データ", "DIV2K Validation 100枚"],
        ["ネットワーク", "3層の畳み込みEncoder，3層の転置畳み込みDecoder，中間層の活性化関数: ReLU，"
                    "Encoderの出力層は恒等写像"],
        ["比較手法", "通常AE(実数)，二値CAE，VP-CAE"],
        ["bpp", "2(二値CAE，VP-CAE)．通常AEは量子化なし(上限の目安)"],
        ["NNの学習", "Adam(lr: $10^{-4}$)，100エポック，バッチサイズ32，seed 0"],
        ["Vの学習", "交互最適化: 最大100回，BCD: 最大100周，$\\tilde{D}=128$"],
        ["$\\lambda'$", "0，0.001，0.01，0.1"],
        ["評価指標", "PSNR，スパース率，目視"]],
        col_w=[1.5, 8.0], size=20, row_h=420000, left_cols=(0, 1))
    text_box(s, X0, 5600000, W0, 700000, [
        ("$\\lambda'$: 特徴量のスケールで正規化した係数．$\\lambda=\\lambda' s$($s$: 特徴量の二乗ノルムの平均)", 24)])


def slide_prelim(prs, n):
    """予備実験: V の初期値の比較．"""
    p = n["prelim"]

    def cell(name, lp, key):
        if lp not in p[name]:
            return "-"
        summ = p[name][lp]
        return f"{summ['heldout']['rel_err']:.4f}" if key == "err" else f"{summ['used_patterns']}/128"
    rows = [["Vの初期値", "$\\lambda'=0$ 誤差", "$\\lambda'=0$ 使用数", "$\\lambda'=0.1$ 誤差", "$\\lambda'=0.1$ 使用数"]]
    for name, label in [("v1_bern", "学習特徴量×1"), ("v0.125_bern", "学習特徴量×1/8"), ("v0.0156_bern", "学習特徴量×2/128")]:
        rows.append([label] + [cell(name, lp, key) for lp in (0.0, 0.1) for key in ("err", "used")])
    rows[3][3] = f"**{rows[3][3]}**"
    rows[3][4] = f"**{rows[3][4]}**"
    s = new_slide(prs, "予備実験: Vの初期値の比較", notes=(
        "交互最適化は出発点で結果が変わるため，予備実験で V の初期値の倍率を比べました．"
        "学習特徴量をそのまま使うと，128 個のうち 36 個のパターンしか使われませんでした．"
        "2/128 倍は λ' = 0 で最も誤差が小さいのですが，λ' = 0.1 では使われるパターンが 1 個になりました．"
        "そこで，全ての λ' で安定な 1/8 倍を主条件，2/128 倍を補助条件としました．"
        "どちらも評価画像を見る前に，学習データだけで決めています．"))
    text_box(s, X0, Y0, W0, 500000, ["学習特徴量に定数を掛けてVの初期値を設定し，近似誤差を比較"])
    table(s, X0, 1350000, W0, rows, col_w=[2.2, 1.7, 1.7, 1.7, 1.7], size=20, row_h=430000)
    text_box(s, X0, 3150000, W0, 900000, [
        ("誤差: 学習に使っていない特徴量での相対誤差$\\|\\mathbf{Z}-\\mathbf{V}\\mathbf{A}\\|_F^2/\\|\\mathbf{Z}\\|_F^2$", 20),
        ("使用数: 128個のうち1回以上使われたパターンの数(予備実験は$N=$10,000)", 20)], space_after=2)
    text_box(s, X0, 4250000, W0, 2100000, [
        ("・初期値が大きい×1では，多くのパターンが使われずに残る", 24),
        ("・×2/128は$\\lambda'=0$で最も高精度だが，$\\lambda'=0.1$では使用パターンが**1個**", 24),
        ("→ 全ての$\\lambda'$で安定な×1/8を**主条件**，×2/128を**補助条件**とした", 24),
        ("　(どちらも評価画像を見る前に，学習データのみで決定)", 24)], space_after=4)


def slide_result_lambda(prs, n):
    """実験結果: λ' とスパース性・復元画質．"""
    lam = n["lambda"]
    s = new_slide(prs, "実験結果: λ'とスパース性・復元画質の関係", notes=(
        "主条件で λ' を 0 から 0.1 まで変えた結果です．左がスパース率，右が PSNR です．"
        f"λ' を大きくするとスパース率は {lam['0']['sparsity_valid']:.2f} から {lam['0.1']['sparsity_valid']:.2f} に上がりますが，"
        f"PSNR は {lam['0']['psnr']:.1f} dB から {lam['0.1']['psnr']:.1f} dB に下がりました．"
        "今回は固定長で送っているので，スパースになっても送信するビット数は変わりません．"))
    picture(s, FIG / "fig_lambda.png", X0 + 300000, Y0 + 20000, w=11300000)
    text_box(s, X0, 5000000, W0, 1350000, [
        (f"・$\\lambda'$=0→0.1: スパース率 {lam['0']['sparsity_valid']:.2f}→{lam['0.1']['sparsity_valid']:.2f}，"
         f"PSNR {lam['0']['psnr']:.1f}→**{lam['0.1']['psnr']:.1f} dB**", 24),
        ("・スパース性と復元画質にはトレードオフが存在", 24),
        ("※ VP-CAE主条件(×1/8)の評価画像100枚の平均．固定長のため送信ビット数(2 bpp)は変わらない", 20)],
        space_after=4)


def slide_result_methods(prs, n):
    """実験結果: 各手法の復元画質．"""
    pr, m = n["paired"], n["methods"]
    main, supp = pr["bp_main_lam0"], pr["bp_main_v0.0156_lam0"]
    s = new_slide(prs, "実験結果: 補助条件は二値CAEを1.02 dB上回った", notes=(
        "左は評価画像 100 枚の平均の PSNR，右は二値 CAE との差を画像ごとに示したものです．"
        f"主条件は二値 CAE より平均 {abs(main['mean']):.2f} dB 低く，上回ったのは 100 枚中 {main['wins']} 枚でした．"
        f"補助条件は平均 {supp['mean']:.2f} dB 高く，100 枚全てで上回りました．"
        f"通常 AE との差は {m['ae']['psnr'] - m['bp_main_v0.0156_lam0']['psnr']:.2f} dB です．"
        "V の初期値によって復元画質が大きく変わりました．"))
    picture(s, FIG / "fig_methods.png", X0 + 300000, Y0 + 20000, w=11300000)
    text_box(s, X0, 5400000, W0, 950000, [
        (f"・主条件(×1/8): 二値CAEより{main['mean']:+.2f} dB(100枚中{main['wins']}枚で上回る)", 24),
        (f"・補助条件(×2/128): **{supp['mean']:+.2f} dB**(100枚全てで上回る)，"
         f"通常AEとの差は{m['bp_main_v0.0156_lam0']['psnr'] - m['ae']['psnr']:+.2f} dB", 24)], space_after=2)


def slide_result_images(prs, n):
    """実験結果: 復元画像の目視での比較．"""
    s = new_slide(prs, "実験結果: 補助条件はブロック状の歪みが少ない", notes=(
        "評価の前に原画像の特徴量だけで選んだ代表画像を拡大したものです．"
        "主条件では，平坦な部分に 8×8 画素のブロック状の歪みが目立ちます．"
        "補助条件ではこの歪みが減り，通常 AE に近い見た目になりました．数値は画像全体の PSNR です．"))
    cols = [("原画像", "original"), ("通常AE", "ae"), ("二値CAE", "cae"), ("VP-CAE\n主条件\n(×1/8)", "bp_main_lam0"),
            ("VP-CAE\n補助条件\n(×2/128)", "bp_main_v0.0156_lam0")]
    size, gap, lab_w = 1650000, 180000, 1000000
    x_start = X0 + lab_w + 250000
    for j, (lab, _) in enumerate(cols):
        text_box(s, x_start + j * (size + gap) - 100000, Y0, size + 200000, 950000,
                 [(t, 20) for t in lab.split("\n")], align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.BOTTOM, space_after=0)
    for i, img in enumerate(["0844.png", "0839.png"]):
        y = Y0 + 1000000 + i * (size + 330000)
        text_box(s, X0, y + size // 2 - 250000, lab_w + 200000, 500000, [(img, 20)], align=PP_ALIGN.CENTER,
                 anchor=MSO_ANCHOR.MIDDLE)
        for j, (_, key) in enumerate(cols):
            x = x_start + j * (size + gap)
            picture(s, FIG / f"crop_{img[:-4]}_{key}.png", x, y, w=size, h=size)
            if key != "original":
                v = n["eval"][key]["per_image_psnr"][img]
                text_box(s, x, y + size, size, 300000, [(f"{v:.2f} dB", 20)], align=PP_ALIGN.CENTER)
    text_box(s, X0, 6030000, W0, 330000, [("※ 256×256画素で切り抜き．代表画像は評価前に原画像の特徴量で選定．"
                                           "数値は画像全体のPSNR", 20)])


def slide_summary(prs, n):
    """まとめ．"""
    t = n["timing"]
    s = new_slide(prs, "まとめ", notes=(
        "VP-CAE を実装し，実現性を検証しました．スパース性と復元画質のトレードオフを確認しました．"
        "補助条件では，同じ 2 bpp の二値 CAE より PSNR が 1.02 dB 向上しましたが，結果は V の初期値に大きく影響されます．"
        "課題は，符号化に時間がかかること，seed が 1 つであること，NN が未収束であることです．"
        "今後は，初期化方法の検討，再現性の確認，エントロピー符号化ありの CAE との比較，ビット反転耐性の検証を行います．"))
    text_box(s, X0, Y0, W0, 5550000, [
        "・VP-CAEを実装し，実現性を検証",
        "・スパース性と復元画質のトレードオフを確認",
        "・補助条件では，同一bppの二値CAEよりPSNRが**1.02 dB向上**",
        "・ベクトルパターン行列の初期値が復元画質に大きく影響",
        (f"課題: 符号化(BCD)に約{t['bp_main_lam0']['bcd']:.1f} s/枚，seedは1つのみ，NNは100エポックで未収束", 24),
        "",
        "今後",
        "・ベクトルパターンの初期化方法の検討，複数seedでの再現性の確認",
        "・エントロピー符号化ありCAEとの比較，ビット反転耐性の検証"], space_after=6)


def main():
    """スライドを作って保存する．"""
    n = load_numbers()
    n.update(json.load(open(FIG / "numbers.json")))  # 図と同じ数値(VP-CAE 版の図の出力)を使う
    prs = Presentation(str(TEMPLATE))
    remove_template_slides(prs)
    slide_title(prs)
    slide_problem(prs, n)
    slide_proposal(prs)
    slide_example_vec(prs)
    slide_overview(prs)
    slide_train_features(prs)
    slide_train_patterns(prs)
    slide_sparsity(prs)
    slide_bcd(prs)
    slide_example(prs, title="BCDの計算例: 符号101が求まる", example_ref="4枚目", formula_ref="前スライドの式")
    slide_inference(prs)
    slide_entropy_cae(prs, n)
    slide_setup(prs)
    slide_prelim(prs, n)
    slide_result_lambda(prs, n)
    slide_result_methods(prs, n)
    slide_result_images(prs, n)
    slide_summary(prs, n)
    slide_local(prs, example_ref="4枚目", formula_ref="9枚目の式")
    slide_v_init(prs)
    slide_v_scale(prs)
    prs.save(str(OUT_PPTX))
    print(f"[slides] {OUT_PPTX}({len(prs.slides)} 枚)")


if __name__ == "__main__":
    main()
