"""ex003（order_016，report_016）のゼミ発表スライドを作る．

内容: VP-CAE の Encoder / Decoder を Theis らの CAE と同じ構造にし，3 層構造と比べて Kodak24 で評価した結果．
対象: 研究室のゼミ（先生と研究室のメンバー）．前回までの VP-CAE の説明を聞いていることを前提とする．
図と数値は make_ex003_figures.py が outputs/ex003_kodak_vpcae_theis/figures/slides/ に作ったものを読み込む．
表記は発表スライドに合わせ，コロンは半角の「: 」，括弧は半角とする．

実行例（python-pptx は pptx-render の仮想環境にある）:
    .venv_pytorch/bin/python programs/slides/make_ex003_figures.py
    .ai/pptx-render/.venv_render/bin/python programs/slides/build_ex003_slides.py
"""

import json
import sys
from pathlib import Path

from pptx import Presentation
from pptx.enum.shapes import PP_PLACEHOLDER
from pptx.util import Pt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_bp_ae_slides import (MSO_ANCHOR, PP_ALIGN, TEMPLATE, W0, X0, Y0, add_slide_number, new_slide,  # noqa: E402
                                picture, remove_template_slides, table, text_box)
from build_vpcae_method_slides import INFER_ITEMS, flow  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "outputs" / "ex003_kodak_vpcae_theis" / "figures" / "slides"
OUT_PPTX = ROOT / "slides" / "20261207_vpcae_theis" / "slides_vpcae_theis_20261207.pptx"
AUTHOR = "渡邉光喜"
N = json.load(open(FIG / "numbers.json"))
COLS = [("original", "原画像"), ("3layer", "VP-CAE\n(3層構造)"), ("theis", "VP-CAE\n(Theis構造)"),
        ("cae", "CAE"), ("jp2", "JPEG 2000"), ("jpeg", "JPEG")]
PARAMS = {"theis": (1402592, 1630476), "3layer": (132800, 132707)}  # model.py の各構造の Encoder / Decoder のパラメータ数（D = 96）


def tval(method, bpp, metric="psnr"):
    """表の数値（metrics_at_bpp.csv）を返す．

    Args:
        method (str): 手法名（CSV の method 列）．
        bpp (float): ビットレート．
        metric (str): 指標．
    Returns:
        float: 値．
    """
    for r in N["table"]:
        if r["method"] == method and abs(r["bpp"] - bpp) < 1e-9:
            return r[metric]
    raise KeyError((method, bpp))


def fmt(b):
    """ビットレートの表記（0.25，0.5，1.0，2.0）．

    Args:
        b (float): ビットレート．
    Returns:
        str: 表記．
    """
    return f"{b:.1f}" if b >= 1 else f"{b:g}"


VP3, VPT, CAE = "VP-CAE (3-layer)", "VP-CAE (Theis arch.)", "CAE (ensemble) [ours]"


def slide_title(prs):
    """表紙．"""
    s = prs.slides.add_slide(prs.slide_layouts[0])
    s.shapes.title.text = "VP-CAEのネットワーク構造の比較\n- TheisらのCAEとの比較 -"
    for p in s.shapes.title.text_frame.paragraphs:
        for r in p.runs:
            r.font.size = Pt(36)
    s.placeholders[1].text = AUTHOR
    for ph in list(s.placeholders):
        if ph.placeholder_format.type in (PP_PLACEHOLDER.DATE, PP_PLACEHOLDER.FOOTER):
            ph._element.getparent().remove(ph._element)
    add_slide_number(s, 1)
    s.notes_slide.notes_text_frame.text = (
        "VP-CAE の Encoder と Decoder を，Theis らの CAE と同じ構造にして，論文と同じ Kodak24 で比較した結果を報告します．")


def slide_recap(prs):
    """前回までの VP-CAE．"""
    s = new_slide(prs, "前回まで: VP-CAEは特徴量をパターンの和で近似", notes=(
        "前回までの VP-CAE をおさらいします．Encoder の出力の各位置の特徴量 z を，学習したパターン V と二値の符号 a の積 Va で近似し，a だけを送ります．"
        "特徴量 1 本は画像の 8×8 画素に対応するので，パターン数が D チルダのとき，ビットレートは D チルダ割る 64 bpp です．"
        "前回は 3 層の畳み込みの AE を使い，DIV2K で 2 bpp だけを評価しました．"))
    text_box(s, X0 + 1500000, Y0, 9000000, 650000, ["$\\mathbf{z}\\approx\\mathbf{V}\\mathbf{a}$"], size=32,
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    text_box(s, X0, Y0 + 650000, W0, 450000, [
        ("※ $\\mathbf{z}\\in\\mathbb{R}^{D}$: 8×8画素の特徴量，$\\mathbf{V}\\in\\mathbb{R}^{D\\times\\tilde{D}}$: パターン，"
         "$\\mathbf{a}\\in\\{0,1\\}^{\\tilde{D}}$: 送る符号", 22)])
    flow(s, 2150000, 900000, INFER_ITEMS, x_start=X0 + 60000)
    text_box(s, X0, 3500000, W0, 2600000, [
        "・送るのは符号$\\mathbf{a}$のみ: ビットレートは$\\tilde{D}/64$ bpp(固定長)",
        "・AEは量子化なしで学習し，その後に$\\mathbf{V}$を学習(勾配の近似が不要)",
        "・前回: 3層の畳み込みのAE，DIV2Kで2 bppのみ評価"], space_after=8)


def slide_goal(prs):
    """今回の目的．"""
    s = new_slide(prs, "今回の目的: TheisらのCAEと同じ条件で比較", notes=(
        "前回の AE は 3 層の小さなネットワークで，既存手法と同じ条件では比べていませんでした．"
        "そこで今回は，Encoder と Decoder を Theis らの CAE と同じ構造にし，論文の Figure 4 に VP-CAE の線を加えて比較しました．"
        "あわせて，3 層構造と比べて，ネットワークの構造の影響を調べました．"))
    text_box(s, X0, Y0, W0, 2200000, [
        "・前回のAEは3層の小さなネットワークで，既存手法と同じ条件で比べていない",
        "・TheisらのCAE(ICLR 2017)は再現実装があり，Kodak24の結果を論文と比較できる"], space_after=10)
    text_box(s, X0, 2900000, W0, 3000000, [
        "**目的**",
        "① Encoder / DecoderをTheisらのCAEと同じ構造にする",
        "② 論文のFigure 4(Kodak24のレート・歪み曲線)にVP-CAEの線を加えて比較する",
        "③ 3層構造と比べ，ネットワークの構造の影響を調べる"], space_after=10)


def slide_archs(prs):
    """比較する 2 つの構造．"""
    s = new_slide(prs, "比較する構造: 3層構造とTheis構造", notes=(
        "比較する 2 つの構造です．3 層構造は前回と同じ畳み込み 3 層で，潜在の次元だけを 128 から 96 に変えました．"
        "Theis 構造は CAE の論文の Figure 2 と同じで，Residual Block を 3 つずつ持ち，パラメータ数は約 11 倍です．"
        "どちらも量子化を含まない AE として，同じ条件で学習しました．"))
    t3, tt = sum(PARAMS["3layer"]), sum(PARAMS["theis"])
    table(s, X0, Y0 + 100000, W0, [
        ["", "3層構造(前回)", "Theis構造"],
        ["Encoder", "畳み込み3層(4×4, stride 2)", "畳み込み3層 + Residual Block×3"],
        ["Decoder", "転置畳み込み3層 + Sigmoid", "Sub-pixel畳み込み3層 + Residual Block×3"],
        ["活性化関数", "ReLU", "LeakyReLU"],
        ["潜在の次元$D$", "96(前回は128)", "96(論文と同じ)"],
        ["パラメータ数", f"約{t3 / 1e4:.1f}万", f"約{tt / 1e4:.0f}万"]],
        col_w=[1.6, 3.6, 4.4], size=20, row_h=520000, left_cols=(0, 1, 2))
    text_box(s, X0, 4500000, W0, 1500000, [
        "・どちらも縦横1/8の特徴量(1位置 = 8×8画素)",
        "・**構造以外の条件(データ，損失，更新回数，seed)は全て同じ**"], space_after=8)


def slide_setup(prs):
    """実験条件．"""
    s = new_slide(prs, "実験条件", notes=(
        "実験条件です．AE は DIV2K で 100 万更新，3 つの seed で学習しました．更新回数は Theis らの CAE の再現と同じです．"
        "パターン数 D チルダは 16 から 192 の 9 通りで，0.25 から 3 bpp に当たります．"
        "評価は論文と同じ Kodak24 で，CAE，JPEG，JPEG 2000 は再現実装の計測値，Toderici らは論文の図から読み取った値です．"))
    table(s, X0, Y0 + 100000, W0, [
        ["項目", "条件"],
        ["AEの学習", "DIV2K Train 800枚，128×128の切り出し，MSE，Adam，100万更新"],
        ["seed", "0, 1, 2(3 seedの平均と標準偏差)"],
        ["パターン数$\\tilde{D}$", "16, 24, 32, 48, 64, 96, 128, 160, 192(0.25〜3.0 bpp)"],
        ["符号", "固定長(エントロピー符号化なし)"],
        ["評価", "Kodak24(24枚)のPSNR，SSIM，MS-SSIM"],
        ["比較手法(計測値)", "CAE(Theis et al.)，JPEG，JPEG 2000: 再現実装で計測"],
        ["比較手法(論文値)", "Toderici et al.: 論文の図から読み取り"]],
        col_w=[2.4, 7.6], size=20, row_h=540000, left_cols=(0, 1))


def slide_prelim(prs):
    """予備実験: V の初期値．"""
    s = new_slide(prs, "予備実験: Vの初期値は小さい倍率が良い", notes=(
        "V の学習の設定を，再現した CAE の Encoder と Decoder を使った予備実験で決めました．評価は DIV2K の検証パッチです．"
        "V の初期値の倍率は，2 割る D チルダが 1/8 より平均で 0.6 dB 良く，前回と同じ傾向でした．"
        "特徴量の平均を引いてから近似するかどうかは，ほとんど差がありませんでした．"
        "学習した AE でも確認し，0.1 dB 以上良い設定はありませんでした．"))
    pr = {(r["c"], bool(r["center"]), r["dt"]): r["psnr"] for r in N["prelim"]}
    rows = [["$\\mathbf{V}$の初期値の倍率", "平均を引く", "$\\tilde{D}=32$", "$\\tilde{D}=64$", "$\\tilde{D}=128$", "平均"]]
    order = [("2/Dt", True), ("2/Dt", False), ("1/8", False), ("1/8", True)]
    for c, ce in order:
        vals = [pr[(c, ce, d)] for d in (32, 64, 128)]
        mean = f"{sum(vals) / 3:.2f}"
        rows.append(["$2/\\tilde{D}$" if c == "2/Dt" else "$1/8$", "する" if ce else "しない",
                     *[f"{v:.2f}" for v in vals], f"**{mean}**" if (c, ce) == order[0] else mean])
    table(s, X0, Y0 + 100000, W0, rows, col_w=[2.6, 1.6, 1.5, 1.5, 1.5, 1.4], size=20, row_h=500000)
    text_box(s, X0, Y0 + 2700000, W0, 450000, [("PSNR [dB]，DIV2Kの検証パッチ200枚，TheisらのCAE(再現)のEncoder / Decoderを使用", 18)])
    text_box(s, X0, 4300000, W0, 1800000, [
        "・倍率は$2/\\tilde{D}$が**1/8より平均0.6 dB高い**(前回と同じ傾向)",
        "・平均を引くかどうかの差は0.01 dB未満",
        "・学習したAEで確認しても，0.1 dB以上良い設定はなかった"], space_after=6)


def slide_curves(prs):
    """AE の学習曲線．"""
    fin = N["finished"]
    lo_t, hi_t = min(f["final_val_psnr"] for f in fin["theis"]), max(f["final_val_psnr"] for f in fin["theis"])
    lo_3, hi_3 = min(f["final_val_psnr"] for f in fin["3layer"]), max(f["final_val_psnr"] for f in fin["3layer"])
    s = new_slide(prs, "AEの学習: Theis構造のAEは約8 dB高い", notes=(
        f"AE の学習曲線です．縦軸は量子化しない AE の検証 PSNR で，3 seed の平均と標準偏差です．"
        f"100 万更新の時点で，Theis 構造は {lo_t:.1f} から {hi_t:.1f} dB，3 層構造は {lo_3:.1f} から {hi_3:.1f} dB で，Theis 構造の方が約 8 dB 高くなりました．"
        "どちらも学習と検証の差はなく，過学習は見られません．"))
    picture(s, FIG / "fig_curves.png", X0, Y0 + 50000, w=7000000)
    text_box(s, X0 + 7150000, Y0 + 400000, W0 - 7150000, 4000000, [
        ("100万更新時の検証PSNR", 22),
        (f"・Theis構造: {lo_t:.1f}〜{hi_t:.1f} dB", 22),
        (f"・3層構造: {lo_3:.1f}〜{hi_3:.1f} dB", 22),
        ("", 12),
        ("・過学習はなし", 22),
        ("・学習率は検証PSNRの停滞で$10^{-4}$から$10^{-5}$に下げた", 22)], space_after=6)
    text_box(s, X0, Y0 + 4250000, 7000000, 450000, [("量子化なしのAE，DIV2Kの検証パッチ200枚，3 seedの平均±標準偏差", 16)])


def slide_rd(prs):
    """レート・歪み曲線．"""
    s = new_slide(prs, "結果: 3つの指標全てで既存手法を下回る", notes=(
        "Kodak24 のレート・歪み曲線です．論文の Figure 4 と同じく，左から PSNR，SSIM，MS-SSIM で，VP-CAE の 2 本の線を加えました．"
        "緑が Theis 構造，ピンクが 3 層構造で，塗りつぶしは 3 seed の標準偏差ですが，ほとんど見えないほど小さいです．"
        "VP-CAE は，どちらの構造でも，3 つの指標全てで，全てのビットレートで全ての既存手法を下回りました．"
        "エントロピー符号化を使わない Toderici らの手法と比べても低い結果です．"))
    picture(s, FIG / "fig_rd_all.png", X0, Y0 + 200000, w=W0)
    text_box(s, X0, Y0 + 4500000, W0, 900000, [
        ("・PSNR，SSIM，MS-SSIMの全てで，VP-CAEは全ての既存手法を下回る", 22),
        ("Kodak24の平均．VP-CAEは3 seedの平均(塗りつぶしは標準偏差)．Toderici et al.のみエントロピー符号化なし", 16)],
        space_after=4)


def slide_table(prs):
    """数値の比較．"""
    d05, d20 = tval(VPT, 0.5) - tval(CAE, 0.5), tval(VPT, 2.0) - tval(CAE, 2.0)
    s = new_slide(prs, f"結果: Theis構造でもCAEより{-d05:.1f}〜{-d20:.1f} dB低い", notes=(
        f"主なビットレートでの 3 つの指標です．Theis 構造の VP-CAE は，CAE より PSNR で 0.5 bpp で {-d05:.1f} dB，2 bpp で {-d20:.1f} dB 低く，"
        "ビットレートが高いほど差が広がりました．SSIM では 0.2 から 0.3，MS-SSIM では 0.08 から 0.16 低く，3 つの指標とも同じ傾向です．"))
    bpps, metrics = [0.5, 1.0, 2.0], [("psnr", "PSNR [dB]", 2), ("ssim", "SSIM", 3), ("msssim", "MS-SSIM", 3)]
    methods = [(VP3, "VP-CAE(3層構造)"), (VPT, "**VP-CAE(Theis構造)**"), ("Toderici et al. (2016b) [paper]", "Toderici(論文値)"),
               ("JPEG (4:2:0, optimized) [ours]", "JPEG"), ("JPEG 2000 [ours]", "JPEG 2000"), (CAE, "CAE(Theis et al.)")]
    rows = [["", *[name if i == 0 else "" for _, name, _ in metrics for i in range(len(bpps))]],
            ["手法 \\ bpp", *[fmt(b) for _ in metrics for b in bpps]]]
    for key, label in methods:
        vals = [f"{tval(key, b, m):.{nd}f}" for m, _, nd in metrics for b in bpps]
        rows.append([label, *([f"**{v}**" for v in vals] if key == VPT else vals)])
    rows.append(["CAEとの差", *[f"{tval(VPT, b, m) - tval(CAE, b, m):+.{1 if m == 'psnr' else 3}f}"
                               for m, _, _ in metrics for b in bpps]])
    gf = table(s, X0, Y0 + 50000, W0, rows, col_w=[2.6] + [1.0] * 9, size=16, row_h=440000)
    for k in range(len(metrics)):  # 指標名の見出しを 3 列ずつ結合する
        gf.table.cell(0, 1 + 3 * k).merge(gf.table.cell(0, 3 + 3 * k))
    text_box(s, X0, Y0 + 50000 + 440000 * len(rows) + 50000, W0, 1300000, [
        ("Kodak24の平均．VP-CAEは3 seedの平均(PSNRの標準偏差は0.2 dB以下)．「CAEとの差」はVP-CAE(Theis構造) − CAE", 14),
        ("・3つの指標全てでCAEを下回り，PSNRの差はビットレートが高いほど広がる", 22)], space_after=6)


def slide_arch_effect(prs):
    """構造の比較．"""
    g = N["gap"]
    d_ae = g["theis"]["ae_only"] - g["3layer"]["ae_only"]
    diffs = [tval(VPT, b) - tval(VP3, b) for b in (0.25, 0.5, 1.0, 2.0)]
    s = new_slide(prs, f"構造の比較: Theis構造でVP-CAEは約{sum(diffs) / 4:.1f} dB向上", notes=(
        f"構造の比較です．Theis 構造にすると，VP-CAE の PSNR は全てのビットレートで約 {sum(diffs) / 4:.1f} dB 上がりました．"
        f"ただし，量子化しない AE 単体では差が {d_ae:.1f} dB あったので，その約 3 分の 1 しか VP-CAE には反映されていません．"))
    table(s, X0, Y0 + 100000, W0, [
        ["", "0.25 bpp", "0.5 bpp", "1.0 bpp", "2.0 bpp", "AE単体(量子化なし)"],
        ["3層構造", *[f"{tval(VP3, b):.2f}" for b in (0.25, 0.5, 1.0, 2.0)], f"{g['3layer']['ae_only']:.2f}"],
        ["Theis構造", *[f"{tval(VPT, b):.2f}" for b in (0.25, 0.5, 1.0, 2.0)], f"{g['theis']['ae_only']:.2f}"],
        ["差", *[f"**{d:+.2f}**" for d in diffs], f"{d_ae:+.2f}"]],
        col_w=[1.8, 1.5, 1.5, 1.5, 1.5, 2.6], size=20, row_h=520000)
    text_box(s, X0, Y0 + 2350000, W0, 450000, [("PSNR [dB]，Kodak24，3 seedの平均", 16)])
    text_box(s, X0, Y0 + 3000000, W0, 2000000, [
        "・**Theis構造は全てのビットレートで約2.7 dB高い**(差はほぼ一定)",
        f"・ただしAE単体の差({d_ae:.1f} dB)の約1/3しか反映されない",
        "・SSIM，MS-SSIMも全てのビットレートでTheis構造が高い"], space_after=8)


def crop_grid(slide, name, bpps, y0):
    """復元画像の切り出しを格子状に並べる（列: 手法，行: ビットレート）．

    Args:
        slide: スライド．
        name (str): 画像名．
        bpps (list[float]): 行のビットレート．
        y0 (int): 上端（EMU）．
    """
    info = N["crops"][name]
    label_w, gap = 700000, 50000
    cw = (W0 - label_w) // len(COLS)
    img = cw - gap
    for j, (_, title) in enumerate(COLS):
        text_box(slide, X0 + label_w + j * cw, y0, cw, 480000, [(ln, 16) for ln in title.split("\n")], align=PP_ALIGN.CENTER,
                 anchor=MSO_ANCHOR.BOTTOM, space_after=0)
    y = y0 + 520000
    for bpp in bpps:
        text_box(slide, X0, y, label_w, img, [(fmt(bpp), 18), ("bpp", 16)], align=PP_ALIGN.CENTER,
                 anchor=MSO_ANCHOR.MIDDLE, space_after=0)
        cells = info["rows"][f"{bpp:g}"]
        for j, (key, _) in enumerate(COLS):
            x = X0 + label_w + j * cw
            if key == "original":
                if bpp == bpps[0]:
                    picture(slide, FIG / f"crop_{name}_original.png", x, y, w=img, h=img)
                continue
            if key not in cells:
                text_box(slide, x, y, img, img, [("該当なし", 16)], align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
                continue
            picture(slide, FIG / f"crop_{name}_{key}_{bpp:g}.png", x, y, w=img, h=img)
            c = cells[key]
            text_box(slide, x - 20000, y + img, img + 40000, 300000, [(f"{c['psnr']:.1f} dB / {c['bpp']:.2f} bpp", 13)],
                     align=PP_ALIGN.CENTER, space_after=0)
        y += img + 330000


def slide_images(prs, name, bpps, title, notes, tag):
    """復元画像の比較．"""
    s = new_slide(prs, title, notes=notes)
    crop_grid(s, name, bpps, Y0 + 40000)
    text_box(s, X0, Y0 + 5130000, W0, 400000, [
        (f"{name}，128×128画素を拡大．{tag}．各画像の下はPSNRと実際のビットレート", 14)], space_after=0)


def slide_ae_only(prs):
    """量子化なしの AE の復元画像．"""
    c = N["crops"]["kodim16"]
    vp2 = c["rows"]["2"]["theis"]["psnr"]
    s = new_slide(prs, "原因: ノイズはAEではなくVaによる近似で生じる", notes=(
        "ノイズの原因を調べるため，量子化しない AE 単体の復元画像を見ました．"
        "AE 単体では，どちらの構造でもノイズはなく，Theis 構造は原画像とほとんど区別できません．"
        f"同じ Theis 構造の AE でも，Va で近似すると 2 bpp で {c['aeonly_theis'] - vp2:.0f} dB 下がり，ノイズが現れます．"
        "したがって，画質の低下は AE ではなく，Va による近似で生じています．"))
    items = [("crop_kodim16_original.png", "原画像", None), ("crop_kodim16_aeonly_3layer.png", "AE単体\n(3層構造)", c["aeonly_3layer"]),
             ("crop_kodim16_aeonly_theis.png", "AE単体\n(Theis構造)", c["aeonly_theis"]),
             ("crop_kodim16_theis_2.png", "VP-CAE(Theis構造)\n2.0 bpp", vp2)]
    img, gap = 2500000, 300000
    x0 = X0 + (W0 - 4 * img - 3 * gap) // 2
    for j, (f, label, p) in enumerate(items):
        x = x0 + j * (img + gap)
        text_box(s, x - 150000, Y0, img + 300000, 650000, [(ln, 18) for ln in label.split("\n")], align=PP_ALIGN.CENTER,
                 anchor=MSO_ANCHOR.BOTTOM, space_after=0)
        picture(s, FIG / f, x, Y0 + 700000, w=img, h=img)
        if p is not None:
            text_box(s, x, Y0 + 700000 + img, img, 350000, [(f"{p:.1f} dB", 18)], align=PP_ALIGN.CENTER, space_after=0)
    text_box(s, X0, 4500000, W0, 1600000, [
        "・AE単体ではどちらの構造もノイズなし(Theis構造は原画像とほぼ同じ)",
        f"・同じAEでも，$\\mathbf{{V}}\\mathbf{{a}}$で近似すると**{c['aeonly_theis'] - vp2:.0f} dB低下**し，ノイズが出る"], space_after=6)
    text_box(s, X0, 6050000, W0, 350000, [("kodim16，seed 0，128×128画素を拡大", 14)], space_after=0)


def slide_gap(prs):
    """AE 単体と VP-CAE の差．"""
    g = N["gap"]
    s = new_slide(prs, "画質の低下の大部分はVaによる近似で生じる", notes=(
        f"Kodak24 の平均で比べると，AE 単体は Theis 構造で {g['theis']['ae_only']:.1f} dB ありますが，VP-CAE では 2 bpp でも {g['theis']['2.0']:.1f} dB です．"
        "近似による低下は約 21 dB で，構造による差よりはるかに大きいです．"
        "Theis 構造の AE は高画質ですが，その良さの多くは近似の段階で失われています．"))
    picture(s, FIG / "fig_gap.png", X0, Y0 + 50000, w=7000000)
    text_box(s, X0 + 7150000, Y0 + 400000, W0 - 7150000, 4200000, [
        ("近似による低下(2.0 bpp)", 22),
        (f"・Theis構造: **{g['theis']['ae_only'] - g['theis']['2.0']:.1f} dB**", 22),
        (f"・3層構造: **{g['3layer']['ae_only'] - g['3layer']['2.0']:.1f} dB**", 22),
        ("", 12),
        ("・構造による差(約2.7 dB)より，近似による低下がはるかに大きい", 22)], space_after=6)
    text_box(s, X0, Y0 + 4250000, 7000000, 450000, [("Kodak24，3 seedの平均", 16)])


def slide_discussion(prs):
    """考察．"""
    s = new_slide(prs, "考察: CAEとの差の要因", notes=(
        "CAE との差の要因を考えます．計画の段階で予想した要因は，エントロピー符号化の有無，損失のレートの項の有無，アンサンブルの有無でした．"
        "今回の結果は，もう 1 つの要因を示唆しています．VP-CAE の AE は量子化なしで学習しているので，"
        "Decoder は近似の誤差を含む入力を一度も見ていません．そのため，誤差に対して出力が大きく崩れたと考えられます．"
        "CAE は学習中から丸めた潜在を Decoder に入力しているので，量子化の誤差に慣れています．ただし，これは仮説で，まだ直接は確かめていません．"))
    table(s, X0, Y0 + 100000, W0, [
        ["", "CAE(Theis et al.)", "VP-CAE"],
        ["符号", "エントロピー符号化(可変長)", "固定長"],
        ["損失", "歪み + レート", "歪みのみ(MSE)"],
        ["モデル", "3モデルから画像ごとに選択", "1モデル"],
        ["学習中のDecoderの入力", "**丸めた潜在(誤差を含む)**", "**Encoderの出力そのもの**"]],
        col_w=[2.8, 3.6, 3.6], size=20, row_h=500000, left_cols=(0, 1, 2))
    text_box(s, X0, Y0 + 2850000, W0, 2400000, [
        "・仮説: VP-CAEのDecoderは近似の誤差を学習中に見ていないため，誤差に弱い",
        "　→ 8×8画素ごとのノイズ，AE単体からの約20 dBの低下と整合",
        "・ただし，Decoderの誤差への弱さは**直接は未検証**"], space_after=8)


def slide_summary(prs):
    """まとめと今後の課題．"""
    d = tval(VPT, 0.5) - tval(CAE, 0.5), tval(VPT, 2.0) - tval(CAE, 2.0)
    s = new_slide(prs, "まとめと今後の課題", notes=(
        "まとめです．Theis 構造にすると VP-CAE は約 2.7 dB 良くなりましたが，それでも CAE より大きく低く，"
        "レート・歪み性能では既存手法に及びませんでした．画質の低下の大部分は Va による近似で生じています．"
        "今後は，Decoder が誤差に弱いという仮説の確認と，誤差に強い AE の学習，そして VP-CAE の利点として考えているビット誤りへの強さの検証を進めます．"))
    text_box(s, X0, Y0, W0, 2700000, [
        "**まとめ**",
        "・Theis構造にすると，VP-CAEのPSNRは全てのビットレートで約2.7 dB向上",
        f"・それでもCAEより{-d[0]:.1f}〜{-d[1]:.1f} dB低く，エントロピー符号化なしのToderici et al.にも及ばない",
        "・画質の低下の大部分は$\\mathbf{V}\\mathbf{a}$による近似で生じる"], size=24, space_after=6)
    text_box(s, X0, 3600000, W0, 2500000, [
        "**今後の課題**",
        "・Decoderが近似の誤差に弱いという仮説の検証(潜在にノイズを加える)",
        "・近似の誤差に強いAEの学習(学習中に潜在へノイズを加えるなど)",
        "・VP-CAEの利点の検証: ビット誤りへの強さ"], size=24, space_after=6)


def slide_appendix_ssim(prs):
    """補足: SSIM と MS-SSIM．"""
    s = new_slide(prs, "補足: SSIMとMS-SSIMでも同じ傾向", notes=(
        "補足です．SSIM と MS-SSIM でも，PSNR と同じく，VP-CAE は全ての既存手法を下回り，Theis 構造が 3 層構造より高い結果でした．"))
    picture(s, FIG / "fig_rd_ssim.png", X0 + 300000, Y0 + 150000, w=W0 - 600000)
    text_box(s, X0, Y0 + 5000000, W0, 400000, [("Kodak24の平均．VP-CAEは3 seedの平均(塗りつぶしは標準偏差)", 16)])


def slide_appendix_time(prs):
    """補足: 符号化と復号の時間．"""
    tm = {(r["arch"], r["dt"]): r for r in N["timing"]}
    s = new_slide(prs, "補足: 符号化の時間の大部分はBCD", notes=(
        "補足です．Kodak24 の 1 枚あたりの時間の中央値です．Encoder と Decoder は数ミリ秒ですが，"
        "BCD はパターン数にほぼ比例して増え，192 個では約 0.8 秒かかります．"))
    rows = [["構造", "$\\tilde{D}$", "Encoder [ms]", "BCD [s]", "Decoder [ms]"]]
    for arch, label in (("3layer", "3層構造"), ("theis", "Theis構造")):
        for dt in (16, 64, 192):
            r = tm[(arch, dt)]
            rows.append([label, str(dt), f"{r['time_encoder'] * 1e3:.1f}", f"{r['time_bcd']:.3f}", f"{r['time_decoder'] * 1e3:.1f}"])
    table(s, X0, Y0 + 100000, W0, rows, col_w=[2, 1, 2, 2, 2], size=20, row_h=480000)
    text_box(s, X0, Y0 + 3600000, W0, 1500000, [
        ("Kodak24の1枚(768×512)の中央値，RTX 3090，3 seedの平均", 16),
        ("・BCDの時間は$\\tilde{D}$にほぼ比例し，Encoder / Decoderより1〜2桁長い", 22)], space_after=6)


def main():
    """スライドを作って保存する．"""
    prs = Presentation(str(TEMPLATE))
    remove_template_slides(prs)
    slide_title(prs)
    slide_recap(prs)
    slide_goal(prs)
    slide_archs(prs)
    slide_setup(prs)
    slide_prelim(prs)
    slide_curves(prs)
    slide_rd(prs)
    slide_table(prs)
    slide_arch_effect(prs)
    slide_images(prs, "kodim16", [0.25, 0.5], "復元画像: VP-CAEは8×8画素ごとにノイズが出る", (
        "復元画像です．PSNR の差が平均に近い kodim16 を，数値から機械的に選びました．"
        "VP-CAE は，どちらの構造でも 8×8 画素ごとに色の付いたノイズが出て，0.25 bpp では形が崩れています．"
        "3 層構造の方がノイズは強いです．"), "PSNRの差が平均に近い画像")
    slide_images(prs, "kodim16", [1.0, 2.0], "復元画像: 2.0 bppでもノイズが残る", (
        "高いビットレートでは形は分かるようになりますが，2 bpp でも水面に粒状のノイズが残ります．CAE や JPEG ではこのようなノイズは見られません．"),
        "PSNRの差が平均に近い画像")
    slide_ae_only(prs)
    slide_gap(prs)
    slide_discussion(prs)
    slide_summary(prs)
    slide_appendix_time(prs)  # SSIM と MS-SSIM は結果のスライド（slide_rd，slide_table）に載せたため，補足には入れない
    slide_images(prs, "kodim23", [0.5, 2.0], "補足: CAEとの差が最も大きい画像(kodim23)", (
        "補足です．0.5 bpp で CAE との差が最も大きかった kodim23 です．"), "0.5 bppでCAEとの差が最も大きい画像")
    slide_images(prs, "kodim13", [0.5, 2.0], "補足: CAEとの差が最も小さい画像(kodim13)", (
        "補足です．0.5 bpp で CAE との差が最も小さかった kodim13 です．細かい模様が多い画像では，他の手法も画質が下がるため差が小さくなります．"),
        "0.5 bppでCAEとの差が最も小さい画像")
    prs.save(str(OUT_PPTX))
    print(f"[slides] {OUT_PPTX}({len(prs.slides)} 枚)")


if __name__ == "__main__":
    main()
