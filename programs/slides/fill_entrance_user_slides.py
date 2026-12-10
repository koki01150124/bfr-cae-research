"""ユーザーが作成した大学院入試のスライド（受験番号 90101）の未完成のスライドを埋める．

元のファイル: slides/entrance/slides_entrance_90101_user_original.pptx（ユーザーがアップロードしたものの複製．変更しない）
出力: slides/entrance/slides_entrance_90101_v2.pptx
ユーザーが作成したスライド（1〜5，7〜11，14，16 枚目と非表示のスライド）の内容と図は変更しない．
6 枚目「卒業研究の内容」は，後の「卒業研究の方針」と内容が重なるため削除する（ユーザーの判断）．
その代わりに，7 枚目「研究背景」の発表者ノートの冒頭に，卒業研究の内容に入ることを示す一言を加える．
次のスライドだけを埋める（本文はコンテンツのプレースホルダーに書き，文字の大きさはテンプレートに従う）．
    12 枚目 実験結果         : BER と PSNR の図（make_entrance_figures.py の fig_ber），BER 0.1 での低下
    13 枚目 BFR-CAE の課題   : ビット反転がない場合の画質と，二値の量子化による低下
    15 枚目 大学院での研究計画: 「されなる」を「さらなる」に直し，3 つの検討項目
発表者ノートは，12，13，14，15 枚目に書き，7 枚目の冒頭に一言を加える（14 枚目は図を変更せず，ノートのメモを原稿にする）．
スライド番号は元のファイルのもの（削除前）である．
表記はユーザーのスタイル規約（非表示の 17 枚目）に従う: インデント 0 は 28 pt，インデント 1 は 24 pt，図や表の中は 20 pt まで，
箇条書きは「・」，番号は「1.」を手で書く．見出しは「見出し:」とし，内容をインデント 1 に書く（ユーザーの 2，3，16 枚目と同じ）．

実行例:
    .venv_pytorch/bin/python programs/slides/make_entrance_figures.py
    .ai/pptx-render/.venv_render/bin/python programs/slides/fill_entrance_user_slides.py
"""

import json
import sys
from pathlib import Path

from pptx import Presentation
from pptx.util import Emu, Pt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_bp_ae_slides import PP_ALIGN, W0, X0, Y0, fill_paragraph, picture, table, text_box  # noqa: E402

BODY_Y = Y0

ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "slides" / "entrance"
SRC = DIR / "slides_entrance_90101_user_original.pptx"
OUT = DIR / "slides_entrance_90101_v2.pptx"
FIG = DIR / "figures"
N = json.load(open(FIG / "numbers.json"))


def slide_by_title(prs, title):
    """タイトルが一致する（表示されている）スライドを返す．

    Args:
        prs (Presentation): プレゼンテーション．
        title (str): タイトル．
    Returns:
        pptx.slide.Slide: スライド．
    """
    hits = [s for s in prs.slides if s.shapes.title is not None and s.shapes.title.text.strip() == title
            and s._element.get("show") != "0"]
    assert len(hits) == 1, (title, len(hits))
    return hits[0]


def body(slide):
    """コンテンツのプレースホルダー（idx 1）を返す．"""
    return [ph for ph in slide.placeholders if ph.placeholder_format.idx == 1][0]


def set_body(slide, lines, height=None):
    """コンテンツのプレースホルダーに段落を書く（文字の大きさはテンプレートの段落レベルに従う）．

    Args:
        slide: スライド．
        lines (list[tuple[int, str]]): (インデント, 文字列)．文字列は ** で赤字の強調にできる．
        height (int | None): プレースホルダーの高さ（EMU）．None なら変えない．
    """
    ph = body(slide)
    tf = ph.text_frame
    for p in list(tf.paragraphs)[1:]:
        p._p.getparent().remove(p._p)
    for i, (level, text) in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        for r in list(p.runs):
            r._r.getparent().remove(r._r)
        p.level = level
        fill_paragraph(p, text, {0: 28, 1: 24, 2: 20}[level])
    if height is not None:  # 位置と幅も明示する（高さだけを設定すると，レイアウトから継承した幅が 0 になる）
        ph.left, ph.top, ph.width, ph.height = Emu(X0), Emu(BODY_Y), Emu(W0), Emu(height)


def set_notes(slide, text):
    """発表者ノートを書く．"""
    slide.notes_slide.notes_text_frame.text = text


def remove_overview(prs):
    """6 枚目「卒業研究の内容」を削除し，「研究背景」のノートの冒頭に一言を加える．"""
    s = slide_by_title(prs, "卒業研究の内容")
    ids = prs.slides._sldIdLst
    sid = [x for x in ids if prs.slides.get(int(x.get("id"))) is s][0]
    prs.part.drop_rel(sid.rId)
    ids.remove(sid)
    bg = slide_by_title(prs, "研究背景")
    lead = "次に，卒業研究の内容について説明します．私は，ニューラルネットワークを用いた画像圧縮・伝送に関する研究に取り組んでいます．"
    old = bg.notes_slide.notes_text_frame.text
    if not old.startswith(lead):
        bg.notes_slide.notes_text_frame.text = lead + "\n" + old


def fill_result(prs):
    """12 枚目: 実験結果．"""
    c, b = N["ber"]["cae"], N["ber"]["bfr_cae_fixed"]
    s = slide_by_title(prs, "実験結果")
    set_body(s, [(0, "通信路のビット反転率(BER)を変えて，復号画像のPSNRを評価")], height=600000)
    picture(s, FIG / "fig_ber.png", X0, 1450000, w=7000000)
    text_box(s, X0 + 7150000, 1700000, W0 - 7150000, 3600000, [
        ("BER 0.1でのPSNRの低下:", 24),
        (f"　CAE: {c['drop']:.2f} dB", 24),
        (f"　BFR-CAE: **{b['drop']:.2f} dB**", 24),
        ("", 12),
        ("→ ビット反転による劣化を", 24),
        ("　**約1/3に抑制**", 24)], space_after=4)
    text_box(s, X0, 5700000, W0, 400000, [
        ("評価画像: Kodak24，2 bpp，学習時のBER 0.1，3回の試行の平均と標準偏差", 20)], space_after=0)
    set_notes(s, "実験結果です．Kodak24 の画像を用いて，通信路のビット反転率を 0 から 0.1 まで変えたときの，復号画像の PSNR を評価しました．"
                 f"灰色が従来の CAE，青色が BFR-CAE です．ビット反転率 0.1 での PSNR の低下は，CAE が {c['drop']:.2f} dB であるのに対し，"
                 f"BFR-CAE は {b['drop']:.2f} dB で，ビット反転による劣化を約 3 分の 1 に抑えられました．")


def fill_issue(prs):
    """13 枚目: BFR-CAE の課題．"""
    c, b, v = N["ber"]["cae"], N["ber"]["bfr_cae_fixed"], N["vpcae"]
    s = slide_by_title(prs, "BFR-CAEの課題")
    set_body(s, [
        (0, "ビット反転が発生していない場合の復元画質"),
        (1, f"BER 0では，BFR-CAEはCAEより**{c['psnr_ber0'] - b['psnr_ber0']:.2f} dB低い**"
            f"(CAE {c['psnr_ber0']:.2f} dB，BFR-CAE {b['psnr_ber0']:.2f} dB)"), (0, ""),
        (0, "原因: 量子化で潜在表現を0と1に制限")], height=2000000)
    table(s, X0 + 1600000, 3150000, W0 - 3200000, [
        ["", "Decoderへの入力", "PSNR [dB]"],
        ["量子化なしのAE", "実数(そのままでは送れない)", f"{v['ae']:.2f}"],
        ["0/1に量子化したCAE", "0と1のみ", f"**{v['binary_cae']:.2f}**"]],
        col_w=[2.8, 3.4, 1.4], size=20, row_h=520000, left_cols=(0, 1))
    text_box(s, X0, 4760000, W0, 350000, [("同じネットワーク，DIV2K Validation 100枚，2 bpp，ビット反転なし", 20)],
             align=PP_ALIGN.CENTER, space_after=0)
    text_box(s, X0, 5200000, W0, 1100000, [
        (f"0/1の量子化だけで**{v['ae'] - v['binary_cae']:.1f} dB低下**", 28),
        ("→ 送るのは0と1のまま，Decoderには実数を入力したい", 28)], space_after=2)
    set_notes(s, "BFR-CAE の課題です．ビット反転が発生していない場合，BFR-CAE の PSNR は CAE より "
                 f"{c['psnr_ber0'] - b['psnr_ber0']:.2f} dB 低くなりました．"
                 "原因として，量子化で潜在表現を 0 と 1 に制限していることに着目しました．"
                 f"同じネットワークで比べると，量子化しない AE は {v['ae']:.2f} dB ですが，0 と 1 に量子化すると {v['binary_cae']:.2f} dB になり，"
                 f"量子化だけで {v['ae'] - v['binary_cae']:.1f} dB 下がります．Decoder への入力が 0 と 1 に限られるためと考えられます．"
                 "そこで，送るのは 0 と 1 のまま，Decoder には実数を入力できる方法を考えました．")


def fill_policy_notes(prs):
    """14 枚目: 卒業研究の方針（図は変更せず，発表者ノートだけを書く）．"""
    v = N["vpcae"]
    s = slide_by_title(prs, "卒業研究の方針")
    set_notes(s, "そこで卒業研究では，BFR-CAE の改良として VP-CAE，Vector Pattern Compressive Autoencoder を提案します．"
                 "まず，量子化を含まない Encoder と Decoder を学習し，固定します．"
                 "次に，Encoder が出力する実数の特徴量 z を，学習したベクトルパターンの和 Va で近似します．"
                 "a は各ベクトルパターンを使うかどうかを表す 0 と 1 のフラグで，送信するのはこのフラグだけです．"
                 "受信側では，送受信側で共有したベクトルパターン V を用いて Va を計算し，Decoder に入力します．"
                 "送るのは 0 と 1 のままですが，Decoder には実数を入力できます．"
                 f"同じネットワークで予備的に比べたところ，0/1 に量子化した CAE より {v['vpcae'] - v['binary_cae']:.1f} dB 高い画質が得られました．"
                 "今後は，VP-CAE のビット反転への耐性を確かめ，従来手法との定量的な比較を進めます．")


def fill_plan(prs):
    """15 枚目: 大学院での研究計画．"""
    s = slide_by_title(prs, "大学院での研究計画")
    set_body(s, [
        (0, "BFR-CAEのさらなる改良:"), (1, "様々な通信誤りの条件下で，高品質な画像復元を実現する"), (0, ""),
        (0, "1. 潜在表現の符号化・復号方法の検討"), (1, "VP-CAEのビット反転耐性の検証，近似の誤差に強いAEの学習"),
        (0, "2. 損失関数の検討"), (1, "復元画質とビット反転耐性の関係を明らかにする"),
        (0, "3. 既存の画像圧縮手法との比較"), (1, "改良した手法の有効性と適用範囲を定量的に評価する"),
        (0, "研究成果は学会発表や論文執筆を通じて発信する")])
    set_notes(s, "大学院での研究計画です．卒業研究で取り組む BFR-CAE をさらに改良し，様々な通信誤りの条件下で高品質な画像復元を実現することを目指します．"
                 "1 つ目に，潜在表現の符号化と復号の方法を検討します．VP-CAE のビット反転への耐性を確かめ，近似の誤差に強い AE の学習に取り組みます．"
                 "2 つ目に，損失関数を検討し，復元画質とビット反転耐性の関係を明らかにします．"
                 "3 つ目に，既存の画像圧縮手法と比べ，改良した手法の有効性と適用範囲を定量的に評価します．"
                 "研究成果は，学会発表や論文執筆を通じて発信します．")


def main():
    """未完成のスライドを埋めて保存する．"""
    prs = Presentation(str(SRC))
    remove_overview(prs)
    fill_result(prs)
    fill_issue(prs)
    fill_policy_notes(prs)
    fill_plan(prs)
    prs.save(str(OUT))
    print(f"[slides] {OUT}（{len(prs.slides)} 枚，表示 {sum(s._element.get('show') != '0' for s in prs.slides)} 枚）")


if __name__ == "__main__":
    main()
