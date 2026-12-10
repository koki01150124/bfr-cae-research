"""大学院入試のプレゼンテーション（受験番号 90101）を作る．

内容: 進学希望理由書の 3 項目（志望動機，卒業研究の内容，研究計画・抱負）を詳しく説明する．
発表日 2026-12-19（土），発表 10 分程度，質疑 20 分程度．山富先輩による確認 2026-12-16（水）．
本編の構成はユーザーの構成案（自己紹介，これまでの活動，志望動機，卒業研究（研究背景 → CAE を用いた画像圧縮 → CAE の課題 → 研究目的
→ 提案手法 BFR-CAE → 実験結果 → BFR-CAE の課題 → 卒業研究の方針），大学院での研究計画，大学院での抱負）に従う．
卒業研究の方針では，BFR-CAE の改良として VP-CAE を示す．VP-CAE の詳細な結果と研究の進め方は，質疑用の補足に置く．
テンプレートは .ai/ai-pptx-kit/templates/research.pptx を用いる．
数値は make_entrance_figures.py の numbers.json と，ex003 のスライド用の数値（report_016）から読み込む．
表記はコロンを半角の「: 」，括弧を半角とし，noise の訳語は「ノイズ」とする．

実行例:
    .venv_pytorch/bin/python programs/slides/make_entrance_figures.py
    .ai/pptx-render/.venv_render/bin/python programs/slides/build_entrance_slides.py
"""

import json
import sys
from pathlib import Path

from pptx import Presentation
from pptx.enum.shapes import PP_PLACEHOLDER
from pptx.util import Pt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_bp_ae_slides import (MSO_ANCHOR, PP_ALIGN, TEMPLATE, W0, X0, Y0, add_slide_number, arrow, new_slide,  # noqa: E402
                                picture, rect, remove_template_slides, table, text_box)
from build_vpcae_method_slides import LIGHT, flow  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "slides" / "entrance"
FIG = OUT_DIR / "figures"
OUT_PPTX = OUT_DIR / "slides_entrance_90101.pptx"
EX3 = ROOT / "outputs" / "ex003_kodak_vpcae_theis" / "figures" / "slides"
N = json.load(open(FIG / "numbers.json"))
N3 = json.load(open(EX3 / "numbers.json"))
EXAM_NO, NAME = "90101", "渡邉 光喜"


def t3(method, bpp, metric="psnr"):
    """ex003 の表（metrics_at_bpp）の値を返す．"""
    for r in N3["table"]:
        if r["method"] == method and abs(r["bpp"] - bpp) < 1e-9:
            return r[metric]
    raise KeyError((method, bpp))


def slide_title(prs):
    """表紙．"""
    s = prs.slides.add_slide(prs.slide_layouts[0])
    s.shapes.title.text = "大学院入試プレゼンテーション"
    for p in s.shapes.title.text_frame.paragraphs:
        for r in p.runs:
            r.font.size = Pt(40)
    s.placeholders[1].text = f"受験番号 {EXAM_NO}\n{NAME}"
    for ph in list(s.placeholders):
        if ph.placeholder_format.type in (PP_PLACEHOLDER.DATE, PP_PLACEHOLDER.FOOTER):
            ph._element.getparent().remove(ph._element)
    add_slide_number(s, 1)
    s.notes_slide.notes_text_frame.text = (
        f"受験番号 {EXAM_NO}，{NAME}です．進学希望理由書に書いた，志望動機，卒業研究の内容，研究計画と抱負について説明します．")


def slide_profile(prs):
    """自己紹介．"""
    s = new_slide(prs, "自己紹介", notes=(
        "自己紹介です．二宮研究室と AI R&D Center に所属し，深層学習を用いた画像圧縮の研究に取り組んでいます．"))
    text_box(s, X0, Y0, W0, 5200000, [
        ("名前", 24), (f"　　{NAME}", 32), ("", 8),
        ("所属", 24), ("　　情報学部 情報学科 人工知能専攻", 28), ("　　二宮研究室，AI R&D Center", 28), ("", 8),
        ("研究分野", 24), ("　　深層学習を用いた画像圧縮", 28)], space_after=2)


def slide_activities(prs):
    """これまでの活動．"""
    s = new_slide(prs, "これまでの活動", notes=(
        "これまでの活動です．研究室と AI R&D Center では，2026 年 9 月に電子情報通信学会ソサイエティ大会で学会発表を行い，"
        "11 月には産学交流フォーラムで発表しました．産学連携として，バンダイナムコエクスペリエンスとのプロジェクトに参加しました．"
        "SA として，論理回路，プログラミング実習，共通基盤 WS2B の授業を補助しました．"
        "学生自治会運営委員会では，令和 7 年度の新入生歓迎会を企画し，広報局と管理局の局長として後輩の指導にも取り組みました．"))
    items = [("二宮研究室 / AI R&D Center", ["電子情報通信学会ソサイエティ大会での学会発表(2026年9月)", "産学交流フォーラムでの発表(2026年11月)"]),
             ("産学連携", ["バンダイナムコエクスペリエンス"]),
             ("SA(Student Assistant)", ["論理回路，プログラミング実習，共通基盤WS2B"]),
             ("学生自治会運営委員会", ["令和7年度 新入生歓迎会の企画者", "広報局・管理局の局長，後輩の指導"])]
    lines = []
    for head, subs in items:
        lines.append((f"・{head}", 26))
        lines += [(f"　　{x}", 22) for x in subs]
        lines.append(("", 8))
    text_box(s, X0, Y0, W0, 5300000, lines, space_after=2)


def slide_motivation(prs):
    """志望動機．"""
    s = new_slide(prs, "志望動機: AI技術者としての能力を高めたい", notes=(
        "志望動機です．私が大学院への進学を志望する理由は，AI に関する専門知識を幅広く深め，AI 技術者としての能力を高めたいからです．"
        "研究室で深層学習を用いた画像圧縮の研究に取り組み，モデルの実装や実験，学会発表を経験しました．"
        "その中で，実験結果を正しく分析し，既存手法の課題を解決するには，数学的な理解と実践的な技術の両方が必要だと実感しました．"
        "大学院では，AI の理論と応用を幅広く学び，自ら課題を発見し解決する能力を養いたいと考えています．"
        "将来は，身につけた専門性を生かし，多様な分野で活躍できる AI 人材を目指します．"))
    w, h, gap = 3600000, 2300000, 570000
    y = Y0 + 300000
    boxes = [("研究室での経験", ["深層学習による画像圧縮", "モデルの実装，実験", "学会発表"]),
             ("実感したこと", ["実験結果の正しい分析と", "課題の解決には", "**数学的な理解**と", "**実践的な技術**の両方が必要"]),
             ("大学院で目指すこと", ["AIの理論と応用を", "幅広く学ぶ", "自ら課題を発見し，", "解決する能力を養う"])]
    for i, (head, lines) in enumerate(boxes):
        x = X0 + 60000 + i * (w + gap)
        rect(s, x, y, w, 520000, [(head, 24)], rounded=False, fill=LIGHT)
        rect(s, x, y + 520000, w, h - 520000, [(ln, 22) for ln in lines], rounded=False)
        if i < 2:
            arrow(s, x + w + 60000, y + h // 2, x + w + gap - 60000, y + h // 2, width=3.0)
    text_box(s, X0, y + h + 500000, W0, 1200000, [
        "将来の目標: 専門性を生かし，**多様な分野で活躍できるAI人材**"], size=28, align=PP_ALIGN.CENTER)


def slide_grad_overview(prs):
    """卒業研究の内容（概要）．"""
    s = new_slide(prs, "卒業研究の内容", notes=(
        "卒業研究の内容です．通信中に発生するビット反転に耐性を持つ畳み込みオートエンコーダ，BFR-CAE の改良に取り組みます．"
        "BFR-CAE は，学習時にビット反転を模擬することで，伝送誤りが起きても画質の低下を抑える手法です．"
        "誤りがない場合の画質に改善の余地があることを確認しており，モデルの構造や学習方法を見直して，復元画質の向上とビット反転耐性の両立を目指します．"))
    text_box(s, X0, Y0 + 200000, W0, 1300000, [
        ("テーマ", 22),
        ("　ビット反転に耐性を持つ畳み込みオートエンコーダ(BFR-CAE)の改良", 28)], space_after=4)
    text_box(s, X0, Y0 + 1700000, W0, 3500000, [
        "・画像圧縮では，伝送誤り(ビット反転)で復元画質が低下する",
        "・BFR-CAE: 学習時にビット反転を模擬し，画質の低下を抑える",
        "・誤りがない場合の復元画質に改善の余地がある",
        "・→ **復元画質の向上とビット反転耐性の両立**を目指す"], space_after=10)


def slide_background(prs):
    """研究背景．"""
    s = new_slide(prs, "研究背景: 深層学習による画像圧縮と伝送誤り", notes=(
        "研究背景です．画像を送るときは，データ量を減らすために圧縮します．"
        "近年は深層学習を用いた画像圧縮が研究され，JPEG 2000 のような従来の規格と同程度の性能が報告されています．"
        "一方で，無線通信などでは，通信の途中でビットが反転する伝送誤りを完全には防げません．"
        "圧縮したデータは短いため，わずかな誤りでも復元画像の画質が大きく下がるおそれがあります．"))
    text_box(s, X0, Y0 + 100000, W0, 5000000, [
        "・画像の送受信では，データ量を減らすために**圧縮**が必要",
        "・深層学習を用いた画像圧縮が研究され，従来の規格(JPEG 2000など)と同程度の性能も報告されている[1]",
        "・無線通信などでは，通信の途中で**ビットが反転する伝送誤り**を完全には防げない",
        "・圧縮したデータは冗長性が小さく，**わずかな誤りでも復元画質が低下**するおそれ",
        "",
        ("[1] L. Theis et al., \"Lossy Image Compression with Compressive Autoencoders,\" ICLR, 2017.", 16)], space_after=12)


def slide_cae(prs):
    """CAE を用いた画像圧縮．"""
    s = new_slide(prs, "CAEを用いた画像圧縮", notes=(
        "本研究で扱う CAE，畳み込みオートエンコーダを用いた画像圧縮の仕組みです．"
        "Encoder で画像を特徴量に変換し，0 と 1 に二値化してビット列として送ります．受信側では Decoder で画像に戻します．"
        "8×8 画素あたり 128 ビットを送るので，ビットレートは 2 bpp です．"
        "Encoder と Decoder は，元の画像と復元画像の二乗誤差が小さくなるように学習します．"))
    items = [("text", "画像$\\mathbf{X}$", 1100000), ("enc", "e", 800000), ("box", "二値化\n(0 / 1)", 1400000),
             ("box", "ビット列\n0110…", 1450000), ("box", "通信路", 1300000), ("dec", "d", 800000),
             ("text", "復元\n画像$\\hat{\\mathbf{X}}$", 1200000)]
    flow(s, Y0 + 400000, 950000, items, x_start=X0 + 30000)
    text_box(s, X0, Y0 + 1700000, W0, 3400000, [
        "・Encoder $e$: 画像を特徴量に変換し，**0と1に二値化**してビット列にする",
        "・Decoder $d$: 受信したビット列から画像を復元する",
        "・8×8画素あたり128 bit(2 bpp)",
        "・元の画像と復元画像の二乗誤差(MSE)が小さくなるように学習",
        ("　(二値化の勾配は近似(Straight-Through Estimator)で計算)", 20)], space_after=10)


def slide_cae_issue(prs):
    """CAE の課題．"""
    c = N["ber"]["cae"]
    s = new_slide(prs, f"CAEの課題: ビット反転で画質が{c['drop']:.1f} dB低下", notes=(
        "CAE の課題です．通信路のビット反転率を変えて，Kodak24 で復元画質を評価しました．"
        f"ビット反転がない場合の PSNR は {c['psnr_ber0']:.2f} dB ですが，ビット反転率が 0.1 になると {c['psnr_ber0.1']:.2f} dB まで，"
        f"{c['drop']:.2f} dB 下がりました．通常の CAE は，ビット反転がない状態で学習しているため，伝送誤りに弱いことが分かります．"))
    picture(s, FIG / "fig_ber_cae.png", X0, Y0 + 50000, w=6900000)
    text_box(s, X0 + 7000000, Y0 + 400000, W0 - 7000000, 4000000, [
        (f"・BER 0: {c['psnr_ber0']:.2f} dB", 22),
        (f"・BER 0.1: {c['psnr_ber0.1']:.2f} dB", 22),
        (f"　→ **{c['drop']:.2f} dB低下**", 22),
        ("", 10),
        ("・ビット反転のない状態で学習しているため，伝送誤りに弱い", 22)], space_after=6)
    text_box(s, X0, Y0 + 4300000, 6900000, 500000, [("Kodak24，2 bpp，3 seedの平均±標準偏差", 14)])


def slide_goal(prs):
    """研究目的．"""
    s = new_slide(prs, "研究目的", notes=(
        "研究目的です．通信中にビット反転が起きても，復元画質が下がりにくい CAE を実現することです．"
        "あわせて，ビット反転がない場合の画質も落とさない，つまり復元画質とビット反転耐性の両立を目指します．"))
    text_box(s, X0, Y0 + 900000, W0, 1600000, [
        "通信中のビット反転に耐性を持つCAEの実現"], size=36, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    text_box(s, X0, Y0 + 2800000, W0, 2200000, [
        "・ビット反転が起きても，復元画質が下がりにくい",
        "・ビット反転がない場合の復元画質も落とさない",
        "・→ **復元画質とビット反転耐性の両立**"], space_after=10)


def slide_bfrcae(prs):
    """BFR-CAE の仕組み．"""
    s = new_slide(prs, "提案手法: BFR-CAE(ビット反転を模擬した学習)", notes=(
        "BFR-CAE は，ビット反転に耐性を持つ畳み込みオートエンコーダです．"
        "Encoder の出力を 0 と 1 に二値化してビット列にし，学習のときに，確率 p でビットを反転させる通信路を模擬します．"
        "反転がない場合の復元と，反転した場合の復元の両方の誤差を小さくするように学習することで，伝送誤りが起きても画質が下がりにくいモデルを目指します．"))
    items = [("text", "$\\mathbf{X}$", 450000), ("enc", "e", 800000), ("box", "二値化\n(0 / 1)", 1400000),
             ("text", "$\\hat{\\mathbf{z}}$", 450000), ("box", "ビット反転\n(確率$p$)", 2000000), ("text", "$\\tilde{\\mathbf{z}}$", 450000),
             ("dec", "d", 800000), ("text", "$\\tilde{\\mathbf{X}}$", 450000)]
    flow(s, Y0 + 200000, 950000, items, x_start=X0 + 200000)
    text_box(s, X0 + 1000000, Y0 + 1350000, W0 - 2000000, 700000, [
        "$L=\\frac{1}{2}\\left\\{\\mathrm{MSE}(\\mathbf{X},\\hat{\\mathbf{X}})+\\mathrm{MSE}(\\mathbf{X},\\tilde{\\mathbf{X}})\\right\\}$"],
        size=28, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    text_box(s, X0, Y0 + 2050000, W0, 450000, [
        ("※ $\\hat{\\mathbf{X}}$: 反転なしの復元画像，$\\tilde{\\mathbf{X}}$: 反転ありの復元画像，$p$: 学習時のビット反転率(0.1)", 20)])
    text_box(s, X0, Y0 + 2700000, W0, 2400000, [
        "・学習時に通信路のビット反転を模擬し，**反転があっても画質が下がりにくい**モデルを学習",
        "・ネットワークの構造はCAEと同じで，**学習方法だけを変える**",
        "・反転なし$\\hat{\\mathbf{X}}$と反転あり$\\tilde{\\mathbf{X}}$の両方の誤差を小さくする"], space_after=10)


def slide_bfr_result(prs):
    """BFR-CAE の効果と課題．"""
    c, b = N["ber"]["cae"], N["ber"]["bfr_cae_fixed"]
    s = new_slide(prs, "実験結果: ビット反転による画質の低下を約1/3に", notes=(
        f"Kodak24 で，通信路のビット反転率を変えて評価した結果です．ビット反転率 0.1 での PSNR の低下は，"
        f"通常の CAE が {c['drop']:.2f} dB であるのに対し，BFR-CAE は {b['drop']:.2f} dB で，約 3 分の 1 になりました．"
        f"一方で，誤りがない場合の PSNR は BFR-CAE の方が {c['psnr_ber0'] - b['psnr_ber0']:.2f} dB 低く，"
        "誤りがない場合の画質に改善の余地があることが分かりました．"))
    picture(s, FIG / "fig_ber.png", X0, Y0 + 50000, w=6900000)
    text_box(s, X0 + 7000000, Y0 + 250000, W0 - 7000000, 4500000, [
        ("BER 0.1での低下", 22),
        (f"・CAE: {c['drop']:.2f} dB", 22),
        (f"・BFR-CAE: **{b['drop']:.2f} dB**", 22),
        ("　→ 約1/3に抑制", 22),
        ("", 10),
        ("誤りがない場合(BER 0)", 22),
        (f"・CAE: {c['psnr_ber0']:.2f} dB", 22),
        (f"・BFR-CAE: {b['psnr_ber0']:.2f} dB", 22),
        ("　→ **画質に改善の余地**", 22)], space_after=4)
    text_box(s, X0, Y0 + 4300000, 6900000, 500000, [("Kodak24，2 bpp，学習時のビット反転率0.1，3 seedの平均±標準偏差", 14)])


def slide_issue(prs):
    """BFR-CAE の課題．"""
    c, b, v = N["ber"]["cae"], N["ber"]["bfr_cae_fixed"], N["vpcae"]
    s = new_slide(prs, "BFR-CAEの課題: 誤りがない場合の画質", notes=(
        f"BFR-CAE の課題です．ビット反転がない場合，BFR-CAE の PSNR は CAE より {c['psnr_ber0'] - b['psnr_ber0']:.2f} dB 低くなりました．"
        "さらに，原因として Encoder の出力を 0 と 1 に二値化していることに着目しました．"
        f"同じネットワークで比べると，二値化しない通常の AE は {v['ae']:.2f} dB，二値化した CAE は {v['binary_cae']:.2f} dB で，"
        f"二値化だけで {v['ae'] - v['binary_cae']:.1f} dB 下がります．Decoder への入力が 0 と 1 に限られ，表現できる情報が制限されるためと考えられます．"))
    text_box(s, X0, Y0 + 100000, W0, 1100000, [
        f"・ビット反転がない場合，BFR-CAEはCAEより**{c['psnr_ber0'] - b['psnr_ber0']:.2f} dB低い**(Kodak24)",
        "・原因として，Encoderの出力を**0と1に二値化**していることに着目"], space_after=8)
    table(s, X0 + 1500000, Y0 + 1250000, W0 - 3000000, [
        ["", "Decoderへの入力", "PSNR [dB]"],
        ["通常AE(量子化なし)", "実数(そのままでは送れない)", f"{v['ae']:.2f}"],
        ["二値CAE(BFR-CAEの量子化)", "0と1のみ", f"**{v['binary_cae']:.2f}**"]],
        col_w=[3.3, 3.0, 1.4], size=20, row_h=560000, left_cols=(0, 1))
    text_box(s, X0, Y0 + 3100000, W0, 400000, [("同じ3層のネットワーク，DIV2K Validation 100枚，2 bpp，ビット反転なし", 14)],
             align=PP_ALIGN.CENTER)
    text_box(s, X0, Y0 + 3600000, W0, 1600000, [
        f"・二値化だけで**{v['ae'] - v['binary_cae']:.1f} dB**低下: Decoderへの入力が0と1に限られる",
        "・→ 送るのは二値のまま，Decoderには実数を入力したい"], space_after=8)


def slide_policy(prs):
    """卒業研究の方針（BFR-CAE の改良としての VP-CAE）．"""
    v = N["vpcae"]
    s = new_slide(prs, "卒業研究の方針: VP-CAEによるBFR-CAEの改良", notes=(
        "卒業研究の方針です．BFR-CAE の改良として，VP-CAE を研究します．"
        "Encoder の出力の特徴量 z を，学習したパターン V の和 Va で近似し，どのパターンを使うかを表す二値の符号 a だけを送ります．"
        "送るのは二値のままですが，Decoder には実数の Va を入力できます．"
        f"同じネットワークで予備的に比べたところ，二値 CAE より {v['vpcae'] - v['binary_cae']:.1f} dB 高い画質が得られました．"
        "今後は，VP-CAE のビット反転への耐性を確かめ，従来手法との定量的な比較を通じて，復元画質とビット反転耐性の両立を目指します．"))
    text_box(s, X0 + 1500000, Y0, 9000000, 600000, ["$\\mathbf{z}\\approx\\mathbf{V}\\mathbf{a}=\\sum_{i}a_i\\mathbf{v}_i$"],
             size=30, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    text_box(s, X0, Y0 + 600000, W0, 400000, [
        ("※ $\\mathbf{z}$: 8×8画素の特徴量(実数)，$\\mathbf{v}_i$: 学習したパターン，$a_i\\in\\{0,1\\}$: パターンを使うかどうか", 18)],
        align=PP_ALIGN.CENTER)
    items = [("text", "$\\mathbf{X}$", 450000), ("enc", "e", 800000), ("text", "$\\mathbf{z}$", 450000),
             ("box", "符号の探索", 1700000), ("text", "$\\mathbf{a}$", 450000), ("box", "通信路", 1250000),
             ("box", "$\\mathbf{V}\\mathbf{a}$", 1000000), ("dec", "d", 800000), ("text", "$\\hat{\\mathbf{X}}$", 450000)]
    flow(s, Y0 + 1100000, 850000, items, x_start=X0 + 60000)
    text_box(s, X0, Y0 + 2150000, W0, 3000000, [
        ("・送るのは二値の符号$\\mathbf{a}$のまま → Decoderには**実数の**$\\mathbf{V}\\mathbf{a}$**を入力**", 24),
        (f"・予備実験: 二値CAEより**+{v['vpcae'] - v['binary_cae']:.1f} dB**(同じネットワーク，ビット反転なし)", 24),
        ("・今後: VP-CAEのビット反転耐性の検証と，従来手法との定量的な比較", 24),
        ("　→ 復元画質の向上とビット反転耐性の両立", 24)], space_after=8)


def slide_vpcae_result(prs):
    """VP-CAE の効果．"""
    v = N["vpcae"]
    s = new_slide(prs, f"補足: VP-CAEの効果(二値CAEより{v['vpcae'] - v['binary_cae']:.1f} dB向上)", notes=(
        f"同じ 3 層のネットワーク，同じ 2 bpp で比べた結果です．VP-CAE の PSNR は {v['vpcae']:.2f} dB で，"
        f"二値 CAE より {v['vpcae'] - v['binary_cae']:.2f} dB 高く，100 枚全ての画像で二値 CAE を上回りました．"
        f"量子化しない通常の AE との差は {v['ae'] - v['vpcae']:.2f} dB まで縮まりました．"))
    picture(s, FIG / "fig_vpcae.png", X0, Y0 + 50000, w=6800000)
    text_box(s, X0 + 6900000, Y0 + 400000, W0 - 6900000, 4000000, [
        (f"・二値CAEより**+{v['vpcae'] - v['binary_cae']:.2f} dB**", 22),
        (f"・100枚中{v['wins']}枚で二値CAEを上回る", 22),
        (f"・通常AEとの差は{v['ae'] - v['vpcae']:.2f} dBまで縮小", 22),
        ("", 10),
        ("ただし，パターンの初期値に強く依存(補足を参照)", 18)], space_after=6)
    text_box(s, X0, Y0 + 4600000, 6800000, 500000, [("同じ3層のネットワーク，DIV2K Validation 100枚，2 bpp，ビット反転なし", 14)])


def slide_theis(prs):
    """既存手法との比較と課題．"""
    s = new_slide(prs, "補足: 既存手法との比較と近似の誤差", notes=(
        "さらに，Encoder と Decoder を既存手法の Theis らの CAE と同じ構造にして，論文と同じ Kodak24 で既存手法と比べました．"
        f"大きなネットワークにすることで VP-CAE の PSNR は約 2.7 dB 上がりましたが，2 bpp で {t3('VP-CAE (Theis arch.)', 2.0):.1f} dB であり，"
        "エントロピー符号化を用いる既存手法には及びませんでした．"
        f"量子化しない AE 単体では {N3['gap']['theis']['ae_only']:.1f} dB あるので，画質の低下の大部分は，Va による近似の誤差で生じています．"))
    picture(s, EX3 / "fig_rd_psnr.png", X0, Y0 + 50000, w=7300000)
    g = N3["gap"]["theis"]
    text_box(s, X0 + 7400000, Y0 + 250000, W0 - 7400000, 4500000, [
        ("・大きなネットワーク(Theis構造)で約2.7 dB向上", 20),
        ("・それでも既存手法には及ばない", 20),
        ("", 10),
        ("Theis構造，Kodak24", 18),
        (f"・AE単体: {g['ae_only']:.1f} dB", 20),
        (f"・VP-CAE(2 bpp): {g['2.0']:.1f} dB", 20),
        (f"　→ **近似で約{g['ae_only'] - g['2.0']:.0f} dB低下**", 20)], space_after=4)
    text_box(s, X0, Y0 + 4600000, 7300000, 500000, [("Kodak24の平均．比較手法は再現実装での計測値(Toderici et al.のみ論文値)", 14)])


def slide_plan(prs):
    """大学院での研究計画．"""
    s = new_slide(prs, "大学院での研究計画", notes=(
        "大学院での研究計画です．卒業研究の BFR-CAE と VP-CAE をさらに改良し，様々な通信誤りの条件で高品質な画像復元を実現することを目指します．"
        "1 つ目に，潜在表現の符号化と復号の方法を検討します．例えば，近似の誤差に強い AE を学習し，VP-CAE の画質を改善します．"
        "2 つ目に，損失関数を検討し，復元画質とビット反転耐性の関係を明らかにします．"
        "3 つ目に，既存の画像圧縮手法と比べ，改良した手法の有効性と適用範囲を定量的に評価します．"))
    w, gap = 3700000, 420000
    items = [("① 符号化・復号の方法", ["潜在表現の表し方を改良", "例: 近似の誤差に強い", "AEの学習"]),
             ("② 損失関数の検討", ["復元画質と", "ビット反転耐性の", "関係を明らかにする"]),
             ("③ 既存手法との比較", ["様々な通信誤りの条件で", "有効性と適用範囲を", "定量的に評価"])]
    for i, (head, lines) in enumerate(items):
        x = X0 + 60000 + i * (w + gap)
        rect(s, x, Y0 + 300000, w, 520000, [(head, 22)], rounded=False, fill=LIGHT)
        rect(s, x, Y0 + 820000, w, 1500000, [(ln, 21) for ln in lines], rounded=False)
    text_box(s, X0, Y0 + 2700000, W0, 2400000, [
        "・目標: 様々な通信誤りの条件下で，**高品質な画像復元**を実現する",
        "・成果は学会発表と論文執筆を通じて発信する"], space_after=10)


def slide_schedule(prs):
    """研究の進め方．"""
    s = new_slide(prs, "補足: 研究の進め方", notes=(
        "研究の進め方です．修士 1 年では，VP-CAE のビット反転への耐性を確かめ，近似の誤差に強い AE と損失関数を検討し，学会で発表します．"
        "修士 2 年では，様々な通信誤りの条件と既存手法との比較で有効性と適用範囲を評価し，論文と修士論文にまとめます．"))
    table(s, X0, Y0 + 200000, W0, [
        ["時期", "内容", "成果の発信"],
        ["修士1年 前期", "VP-CAEのビット反転耐性の検証，BFR-CAEとの比較", ""],
        ["修士1年 後期", "近似の誤差に強いAEと損失関数の検討", "学会発表"],
        ["修士2年 前期", "様々な通信誤りの条件，既存手法との比較", "学会発表，論文投稿"],
        ["修士2年 後期", "有効性と適用範囲の整理", "修士論文"]],
        col_w=[2.0, 5.8, 2.2], size=20, row_h=620000, left_cols=(1,))
    text_box(s, X0, Y0 + 3600000, W0, 600000, [("※ 進捗に応じて内容と時期を調整する", 18)])


def slide_aspiration(prs):
    """抱負．"""
    s = new_slide(prs, "大学院での抱負", notes=(
        "抱負です．研究成果を学会発表や論文執筆を通じて発信し，AI の専門知識と研究能力を高めます．"
        "また，後輩の研究指導にも積極的に取り組み，研究の進め方や得られた知見を共有することで，自身の理解を深め，指導力を養いたいと考えています．"
        "これらを通じて，多様な分野で活躍できる AI 人材を目指します．"))
    text_box(s, X0, Y0 + 200000, W0, 4800000, [
        "・研究成果を**学会発表や論文執筆**を通じて発信し，AIの専門知識と研究能力を高める",
        "",
        "・**後輩の研究指導**に積極的に取り組み，研究の進め方や知見を共有する",
        "　→ 自身の理解を深め，指導力を養う",
        "",
        "・身につけた専門性を生かし，**多様な分野で活躍できるAI人材**を目指す"], size=28, space_after=6)


def slide_appx_vpcae_learning(prs):
    """補足: VP-CAE の学習．"""
    s = new_slide(prs, "補足: VP-CAEのパターンの学習", notes=(
        "補足です．パターン V と符号 a は，学習画像の特徴量から交互最適化で求めます．"
        "a を固定すると V は最小二乗法で，V を固定すると a は 1 ビットずつ反転を試す BCD で求めます．推論時は V を固定して BCD で a を求めます．"))
    text_box(s, X0 + 1000000, Y0 + 100000, W0 - 2000000, 700000, [
        "$\\underset{\\mathbf{V},\\mathbf{A}}{\\min}\\ \\|\\mathbf{Z}-\\mathbf{A}\\mathbf{V}^{\\top}\\|_F^2,\\quad \\mathbf{A}\\in\\{0,1\\}^{N\\times\\tilde{D}}$"],
        size=28, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    table(s, X0, Y0 + 1100000, W0, [
        ["手順", "方法"],
        ["① AEを学習", "画像のMSEで通常のAEを学習(量子化なし)"],
        ["② 特徴量を抽出", "学習画像からEncoderの出力$\\mathbf{z}$を10万本"],
        ["③ $\\mathbf{V}$の更新", "$\\mathbf{A}$を固定し最小二乗法"],
        ["④ $\\mathbf{A}$の更新", "$\\mathbf{V}$を固定し，1 bitずつ反転を試すBCD(Binary Coordinate Descent)"],
        ["推論", "$\\mathbf{V}$を固定したBCDで符号$\\mathbf{a}$を求めて送る"]],
        col_w=[2.2, 7.8], size=20, row_h=540000, left_cols=(0, 1))
    text_box(s, X0, Y0 + 4500000, W0, 500000, [("③と④を交互に繰り返す(最大100回)．ビットレートはパターン数$\\tilde{D}$で決まる($\\tilde{D}/64$ bpp)", 18)])


def slide_appx_init(prs):
    """補足: 初期値への依存．"""
    v = N["vpcae"]
    s = new_slide(prs, "補足: パターンの初期値への依存", notes=(
        f"補足です．VP-CAE の結果は，パターン V の初期値に強く依存しました．初期値の倍率を 1/8 にすると {v['vpcae_main_1_8']:.2f} dB で，"
        f"二値 CAE を下回りました．倍率を小さくすると {v['vpcae']:.2f} dB になりました．その後の実験では，パターン数に応じて倍率を決めています．"))
    table(s, X0 + 1500000, Y0 + 300000, W0 - 3000000, [
        ["$\\mathbf{V}$の初期値", "PSNR [dB]"],
        ["学習特徴量 × 1/8", f"{v['vpcae_main_1_8']:.2f}"],
        ["学習特徴量 × 2/128", f"**{v['vpcae']:.2f}**"],
        ["(参考)二値CAE", f"{v['binary_cae']:.2f}"]],
        col_w=[4, 2], size=22, row_h=600000, left_cols=(0,))
    text_box(s, X0, Y0 + 3000000, W0, 2000000, [
        "・初期値が大きいと，使われないパターンが増え，近似が悪くなる",
        "・その後の実験では倍率を$2/\\tilde{D}$とした(パターン数に応じて調整)"], space_after=8)


def slide_appx_table(prs):
    """補足: 既存手法との比較の数値．"""
    s = new_slide(prs, "補足: 既存手法との比較(Kodak24)", notes="補足です．主なビットレートでの PSNR，SSIM，MS-SSIM です．")
    bpps = [0.5, 1.0, 2.0]
    methods = [("VP-CAE (3-layer)", "VP-CAE(3層構造)"), ("VP-CAE (Theis arch.)", "VP-CAE(Theis構造)"),
               ("Toderici et al. (2016b) [paper]", "Toderici(論文値)"), ("JPEG (4:2:0, optimized) [ours]", "JPEG"),
               ("JPEG 2000 [ours]", "JPEG 2000"), ("CAE (ensemble) [ours]", "CAE(Theis et al.)")]
    metrics = [("psnr", 2), ("ssim", 3), ("msssim", 3)]
    rows = [["", "PSNR [dB]", "", "", "SSIM", "", "", "MS-SSIM", "", ""], ["手法 \\ bpp", *[f"{b:.1f}" for _ in metrics for b in bpps]]]
    for key, label in methods:
        rows.append([label, *[f"{t3(key, b, m):.{nd}f}" for m, nd in metrics for b in bpps]])
    gf = table(s, X0, Y0 + 50000, W0, rows, col_w=[2.6] + [1.0] * 9, size=16, row_h=440000)
    for k in range(3):
        gf.table.cell(0, 1 + 3 * k).merge(gf.table.cell(0, 3 + 3 * k))
    text_box(s, X0, Y0 + 50000 + 440000 * len(rows) + 50000, W0, 500000, [
        ("VP-CAEは3 seedの平均．比較手法は再現実装での計測値(Toderici et al.のみ論文値)", 14)])


def main():
    """スライドを作って保存する．"""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prs = Presentation(str(TEMPLATE))
    remove_template_slides(prs)
    main_slides = (slide_title, slide_profile, slide_activities, slide_motivation, slide_grad_overview, slide_background,
                   slide_cae, slide_cae_issue, slide_goal, slide_bfrcae, slide_bfr_result, slide_issue, slide_policy, slide_plan,
                   slide_aspiration)
    appendix = (slide_vpcae_result, slide_theis, slide_appx_vpcae_learning, slide_appx_init, slide_appx_table, slide_schedule)
    for f in main_slides + appendix:
        f(prs)
    prs.save(str(OUT_PPTX))
    print(f"[slides] {OUT_PPTX}({len(prs.slides)} 枚)")


if __name__ == "__main__":
    main()
