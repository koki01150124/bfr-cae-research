"""二値符号の探索(BCD)を具体的な数値で説明する補足スライドを作る．

発表スライド(2026-12-01)の 6 枚目の例(z = (0.3, 0.7, 0.7)ᵀ，v₁，v₂，v₃)を用いて，
BCD の 1 ビットごとの Δ の計算，判定，符号，残差を表で示す．
・1 枚目: λ = 0.25 で，初期値 a = 0 から符号 101 に到達する例．
・2 枚目: λ = 0 で，110 に止まり最適な 101 に到達しない例(局所解)．
・3 枚目: V の初期化の手順．
・4 枚目: 倍率 c と初期の Va の大きさ，使われるパターン数(予備実験の数値．make_v_init_numbers.py で作成)．
表の数値は本スクリプトの trace_bcd で計算する(programs/ex002_div2k_ae_binary_pattern/patterns.py の
bcd_sweep と同じ更新順・判定で，同じ結果になることを確認済み)．

実行例(python-pptx は pptx-render の仮想環境にある):
    .ai/pptx-render/.venv_render/bin/python programs/slides/build_bcd_supplement_slides.py
"""

import json
import sys
from pathlib import Path

from pptx import Presentation
from pptx.util import Emu

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_bp_ae_slides import (MSO_ANCHOR, PP_ALIGN, TEMPLATE, W0, X0, Y0, algorithm_table,  # noqa: E402
                                new_slide, remove_template_slides, table, text_box)

ROOT = Path(__file__).resolve().parents[2]
OUT_PPTX = ROOT / "slides" / "20261201_bp_ae" / "slides_vpcae_bcd_supplement_20261201.pptx"
V_INIT = ROOT / "outputs" / "ex002_div2k_ae_binary_pattern" / "figures" / "slides_supplement" / "v_init_numbers.json"
Z = [0.3, 0.7, 0.7]
V = [[0.2, 0.5, 0.1], [0.4, 0.1, 0.3], [0.1, 0.2, 0.6]]  # v_1, v_2, v_3


def dot(x, y):
    """ベクトルの内積．

    Args:
        x, y (list[float]): 長さ D のベクトル．
    Returns:
        float: 内積．
    """
    return sum(a * b for a, b in zip(x, y))


def trace_bcd(z, vs, lam, max_sweeps=10):
    """BCD を初期値 a = 0 から実行し，ビットごとの計算の記録を返す．

    Args:
        z (list[float]): 特徴量(長さ D)．
        vs (list[list[float]]): パターン v_i のリスト(K 本，各長さ D)．
        lam (float): λ．
        max_sweeps (int): 最大走査回数．
    Returns:
        list[dict]: 各ビットの記録(sweep，i，from，norm，rv，delta，accept，a，r2)．
    """
    a = [0] * len(vs)
    r = list(z)
    log = []
    for sweep in range(1, max_sweeps + 1):
        flips = 0
        for i, v in enumerate(vs):
            norm, rv = dot(v, v), dot(r, v)
            delta = norm - 2 * rv + lam if a[i] == 0 else norm + 2 * rv - lam
            accept = delta < 0
            prev = a[i]
            if accept:
                sign = -1 if a[i] == 0 else 1  # 0→1 なら r から v を引き，1→0 なら足す
                r = [rk + sign * vk for rk, vk in zip(r, v)]
                a[i] = 1 - a[i]
                flips += 1
            log.append({"sweep": sweep, "i": i + 1, "from": prev, "norm": norm, "rv": rv, "delta": delta,
                        "accept": accept, "a": "".join(map(str, a)), "r2": dot(r, r)})
        if flips == 0:
            break
    return log


def fmt(x, signed=False):
    """数値を小数 2 桁の文字列にする(-0.00 は 0.00 とする)．"""
    x = 0.0 if abs(x) < 5e-9 else x
    return f"{x:+.2f}" if signed else f"{x:.2f}"


def step_rows(log, lam):
    """記録を表の行(走査，ビット，Δ の計算，判定，a，‖r‖²)に変換する．

    Args:
        log (list[dict]): trace_bcd の戻り値．
        lam (float): λ．
    Returns:
        list[list[str]]: 表の本文の行．
    """
    rows = []
    for e in log:
        op = "+" if e["from"] == 1 else "-"
        lam_term = "" if lam == 0 else (f"-{lam:g}" if e["from"] == 1 else f"+{lam:g}")
        rv = fmt(e["rv"])
        rv_txt = f"({rv})" if rv.startswith("-") else rv
        calc = f"${fmt(e['norm'])}{op}2\\times{rv_txt}{lam_term}={fmt(e['delta'], signed=True)}$"
        flip = f"$a_{e['i']}$: {e['from']}→{1 - e['from']}"
        rows.append([f"{e['sweep']}周目", flip, calc, "**採用**" if e["accept"] else "不採用", e["a"], fmt(e["r2"])])
    return rows


HEADER = ["走査", "ビット", "$\\Delta_i$の計算", "判定", "$\\mathbf{a}$", "$\\|\\mathbf{r}\\|_2^2$"]
COL_W = [1.1, 1.5, 4.6, 1.2, 0.9, 1.1]


def common_setup(s, lam, example_ref="6枚目", formula_ref="9枚目の式"):
    """2 枚に共通する例の条件(z，λ，初期値，‖v_i‖²)を上部に書く．"""
    norms = "，".join(f"$\\|\\mathbf{{v}}_{i + 1}\\|_2^2={dot(v, v):.2f}$" for i, v in enumerate(V))
    text_box(s, X0, Y0, W0, 900000, [
        (f"例({example_ref}): $\\mathbf{{z}}=(0.3,0.7,0.7)^{{\\top}}$，$\\lambda={lam:g}$，"
         f"初期値 $\\mathbf{{a}}=(0,0,0)^{{\\top}}$($\\mathbf{{r}}=\\mathbf{{z}}$，$\\|\\mathbf{{r}}\\|_2^2={dot(Z, Z):.2f}$)", 24),
        (norms + f"($\\Delta_i$は{formula_ref}で計算)", 24)], space_after=2)


def slide_example(prs, title="補足: 二値符号の探索の計算例", example_ref="6枚目", formula_ref="9枚目の式"):
    """1 枚目: λ = 0.25 で 101 に到達する例．

    Args:
        prs (pptx.Presentation): スライドを追加するプレゼンテーション．
        title (str): スライドのタイトル．
        example_ref (str): 例を示したスライドの参照(上部の「例(…)」)．
        formula_ref (str): Δ の式の参照．
    """
    lam = 0.25
    log = trace_bcd(Z, V, lam)
    assert log[-1]["a"] == "101", log[-1]
    no_lam = trace_bcd(Z, V, 0.0)
    d2 = next(e["delta"] for e in no_lam if e["i"] == 2 and e["sweep"] == 1)
    s = new_slide(prs, title, notes=(
        "6 枚目の例で，二値符号を BCD で探索する様子を数値で示します．λ は 0.25 とし，全て 0 から始めます．"
        "1 周目では，a1 を 1 にすると Δ が −0.41 と負なので採用します．"
        "a2 は Δ が +0.03 で正なので反転しません．λ がなければ −0.22 で採用されるところで，λ が 1 の数を抑えています．"
        "a3 は Δ が −0.16 で採用し，残差が 0 になります．2 周目はどのビットも Δ が正なので，ここで終了し，101 を送信します．"))
    common_setup(s, lam, example_ref, formula_ref)
    table(s, X0, 1800000, W0, [HEADER] + step_rows(log, lam), col_w=COL_W, size=20, row_h=430000,
          left_cols=())
    text_box(s, X0, 4950000, W0, 1400000, [
        ("・2周目で反転が起きないため終了し，符号 **101** を送信", 24),
        (f"・$a_2$は$\\lambda=0$なら$\\Delta_2={fmt(d2, signed=True)}$で採用される → $\\lambda$が1の数を抑える", 24)],
        space_after=4)


def slide_local(prs, example_ref="6枚目", formula_ref="9枚目の式"):
    """2 枚目: λ = 0 で 110 に止まる例(局所解)．"""
    lam = 0.0
    log = trace_bcd(Z, V, lam)
    assert log[-1]["a"] == "110", log[-1]
    s = new_slide(prs, "補足: BCDは局所解で止まる場合がある", notes=(
        "同じ例で λ を 0 にすると，1 周目で a1 と a2 が 1 になり，110 で止まります．残差の二乗は 0.19 です．"
        "最適な符号は 101 で，残差は 0 ですが，110 から 101 に移るには a2 と a3 を同時に反転する必要があります．"
        "どちらか 1 ビットだけを反転すると目的関数が増えるため，1 ビットずつの BCD では到達できません．"
        "このように，BCD の結果は初期値や更新の順序に依存します．"))
    common_setup(s, lam, example_ref, formula_ref)
    table(s, X0, 1800000, W0, [HEADER] + step_rows(log, lam), col_w=COL_W, size=20, row_h=430000,
          left_cols=())
    text_box(s, X0, 4950000, W0, 1400000, [
        (f"・**110**($\\|\\mathbf{{r}}\\|_2^2={fmt(log[-1]['r2'])}$)で止まるが，最適な符号は101($\\|\\mathbf{{r}}\\|_2^2=0$)", 24),
        ("・101へは2ビットの同時反転が必要で，1ビットずつの探索では到達できない", 24),
        ("　→ 結果は初期値や更新の順序に依存する", 24)], space_after=4)


def slide_v_init(prs):
    """3 枚目: V の初期化の手順．"""
    s = new_slide(prs, "補足: Vの初期化の手順", notes=(
        "V の初期値は，学習特徴量から 128 本をランダムに選び，倍率 c を掛けて作ります．"
        "A の初期値は，各要素を確率 0.5 で 1 とするので，1 つの位置で平均 64 個のパターンが使われる状態から始まります．"
        "最初の更新は V を固定した BCD なので，A の初期値は BCD の出発点にすぎず，結果を左右するのは V の初期値です．"
        "本実験では c を 1/8 とした主条件と，2/128 とした補助条件を評価しました．"))
    text_box(s, X0, Y0 + 50000, W0, 650000, ["$\\mathbf{v}_i^{(0)}=c\\,\\mathbf{z}_{j_i}$　$(i=1,\\ldots,\\tilde{D})$"],
             size=28, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    text_box(s, X0, 1500000, W0, 500000, [
        ("※ $j_i$: 学習特徴量からランダムに選んだ番号(重複なし，seed 0)，$c$: 倍率", 24)])
    algorithm_table(s, X0, 2100000, W0, [
        ["Alg. $\\mathbf{V}$と$\\mathbf{A}$の初期化"],
        ["Req. $\\mathbf{Z}$；学習特徴量($N=$100,000本)，$\\tilde{D}=128$；パターン数，$c$；倍率"],
        ["1. $\\mathbf{Z}$の$N$本から$\\tilde{D}$本をランダムに選ぶ(番号$j_1,\\ldots,j_{\\tilde{D}}$)",
         "2. 選んだ特徴量に$c$を掛けて$\\mathbf{v}_i^{(0)}=c\\,\\mathbf{z}_{j_i}$とする",
         "3. $\\mathbf{A}^{(0)}$の各要素を確率0.5で1とする(1位置あたり平均64個が1)",
         "4. $\\mathbf{V}^{(0)}$を固定したBCDから交互最適化を始める"],
        ["Ret. $\\mathbf{V}^{(0)},\\mathbf{A}^{(0)}$"]], size=20, row_h=400000)
    text_box(s, X0, 5050000, W0, 1300000, [
        ("・本実験: $c=1/8$(主条件)，$c=2/128$(補助条件)", 24),
        ("・最初の更新はBCDなので，結果を左右するのは$\\mathbf{V}^{(0)}$($\\mathbf{A}^{(0)}$はBCDの出発点)", 24)],
        space_after=4)


def slide_v_scale(prs):
    """4 枚目: 倍率 c と初期の Va の大きさ，使われるパターン数．"""
    n = json.load(open(V_INIT))
    c = n["conds"]
    rows = [["倍率 $c$", "初期の$\\|\\mathbf{Va}\\|/\\|\\mathbf{z}\\|$", "初期の誤差", "1回目のBCD後の1の割合", "使われたパターン"]]
    for name, label in [("1", "1"), ("1/8", "1/8(主条件)"), ("2/128", "2/128(補助条件)")]:
        e = c[name]
        it1, fin = e["history"]["iter1"], e["history"]["final"]
        assert it1["used_patterns"] == fin["used_patterns"], name  # 1 回目の BCD 後から最後まで変わらない
        ratio = f"{e['norm_ratio']:.1f}" if e["norm_ratio"] >= 10 else f"{e['norm_ratio']:.2f}"
        rel = f"{e['rel_err']:.0f}" if e["rel_err"] >= 100 else (f"{e['rel_err']:.1f}" if e["rel_err"] >= 1 else f"{e['rel_err']:.2f}")
        rows.append([label, ratio, rel, f"{it1['ones_ratio'] * 100:.1f}%", f"{fin['used_patterns']} / 128"])
    r1 = c["1"]
    s = new_slide(prs, "補足: 倍率cが使われるパターン数を決める", notes=(
        f"倍率 c による違いを，予備実験の数値で示します．c が 1 のままだと，平均 64 個のパターンの和 Va は"
        f"特徴量の約 {r1['norm_ratio']:.0f} 倍の大きさになります．"
        f"そのため最初の BCD でほとんどのフラグが 0 になり，1 の割合は 50% から {r1['history']['iter1']['ones_ratio'] * 100:.1f}% に下がります．"
        "このとき使われなかったパターンは，V の更新で零ベクトルになり，それ以降も使われません．"
        "2/128 倍にすると，64 個の和がちょうど特徴量 1 本分の大きさになり，128 個すべてのパターンが使われました．"))
    table(s, X0, Y0 + 50000, W0, rows, col_w=[2.0, 2.0, 1.4, 2.8, 2.1], size=20, row_h=480000, left_cols=())
    text_box(s, X0, 2900000, W0, 800000, [
        (f"予備実験($N=$10,000，$\\lambda'=0$)．$\\|\\mathbf{{Va}}\\|/\\|\\mathbf{{z}}\\|$は全位置の二乗平均の平方根の比．"
         "誤差: $\\|\\mathbf{{Z}}-\\mathbf{{VA}}\\|_F^2/\\|\\mathbf{{Z}}\\|_F^2$", 20)])
    text_box(s, X0, 3750000, W0, 2600000, [
        (f"・$c=1$では$\\mathbf{{Va}}$が$\\mathbf{{z}}$の約{r1['norm_ratio']:.0f}倍 → 最初のBCDでほとんどの1が0になる", 24),
        ("・最初のBCDで使われないパターンは零ベクトルになり，以後も使われない", 24),
        ("・$c=2/128$: 平均64個の和が特徴量1本分($64\\times 2/128=1$)", 24),
        ("　→ **128個すべてのパターンが使われる**", 24)], space_after=4)


def main():
    """補足スライドを作って保存する．"""
    prs = Presentation(str(TEMPLATE))
    remove_template_slides(prs)
    slide_example(prs)
    slide_local(prs)
    slide_v_init(prs)
    slide_v_scale(prs)
    prs.save(str(OUT_PPTX))
    print(f"[slides] {OUT_PPTX}({len(prs.slides)} 枚)")


if __name__ == "__main__":
    main()
