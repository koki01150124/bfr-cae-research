"""V の初期化の補足スライド用の数値を計算する．

予備実験（学習特徴量 N = 10,000，seed 0，A の初期値は Bernoulli(0.5)）と同じ初期値を
programs/ex002_div2k_ae_binary_pattern/patterns.py の init_patterns で作り，倍率 c ごとに
・初期値での ‖Va‖ と ‖z‖ の比（二乗平均の平方根の比）
・初期値での相対誤差 ‖Z − VA‖²_F / ‖Z‖²_F
・1 位置あたりの 1 の数
を計算する．あわせて，予備実験の履歴（history.json）から，1 回目の BCD の後と最終の 1 の割合と使われたパターン数を読む．
出力は outputs/ex002_div2k_ae_binary_pattern/figures/slides_supplement/v_init_numbers.json である．

実行例:
    .venv_pytorch/bin/python programs/slides/make_v_init_numbers.py
"""

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "outputs" / "ex002_div2k_ae_binary_pattern"
OUT = EXP / "figures" / "slides_supplement" / "v_init_numbers.json"
sys.path.insert(0, str(ROOT / "programs" / "ex002_div2k_ae_binary_pattern"))
from patterns import init_patterns  # noqa: E402

N_PRELIM = 10_000
CONDS = {"1": (1.0, "prelim_v1_bern"), "1/8": (0.125, "prelim_v0.125_bern"), "2/128": (2 / 128, "prelim_v0.0156_bern")}


def init_stats(Z, c):
    """倍率 c の初期値の統計を計算する．

    Args:
        Z (torch.Tensor): 学習特徴量．形状 (N, D)．
        c (float): V の初期値の倍率．
    Returns:
        dict: norm_ratio（‖Va‖/‖z‖），rel_err（初期値の相対誤差），ones_per_position（1 位置あたりの 1 の数），
            v_sq_ratio（‖v_i‖² の平均 / s）．
    """
    V, A, _ = init_patterns(Z, 128, 0, "bernoulli", c)
    Zd, Vd, Ad = Z.double(), V.double(), A.double()
    VA = Ad @ Vd.T
    s = (Zd ** 2).sum(1).mean()
    return {"norm_ratio": float(((VA ** 2).sum(1).mean() / s).sqrt()),
            "rel_err": float(((Zd - VA) ** 2).sum() / (Zd ** 2).sum()),
            "ones_per_position": float(Ad.sum(1).mean()),
            "v_sq_ratio": float((Vd ** 2).sum(0).mean() / s)}


def history_stats(tag):
    """予備実験の履歴から，1 回目の BCD 後と最終の 1 の割合，使われたパターン数，相対誤差を読む．

    Args:
        tag (str): 予備実験のタグ（bp_ae/{tag}/lam0/）．
    Returns:
        dict: init_rel_err，iter1（ones_ratio，used_patterns），final（ones_ratio，used_patterns，rel_err），iterations．
    """
    h = json.load(open(EXP / "bp_ae" / tag / "lam0" / "history.json"))
    it1, last = h["iters"][0], h["iters"][-1]
    return {"init_rel_err": h["init"]["rel_err"],
            "iter1": {"ones_ratio": it1["ones_ratio"], "used_patterns": it1["used_patterns"]},
            "final": {"ones_ratio": last["ones_ratio"], "used_patterns": last["used_patterns"], "rel_err": last["rel_err"]},
            "iterations": len(h["iters"])}


def main():
    """数値を計算して JSON に保存する．"""
    Z = torch.load(EXP / "features" / "features.pt")["train"][:N_PRELIM]
    out = {"n_train": N_PRELIM, "s": float((Z.double() ** 2).sum(1).mean()), "conds": {}}
    for name, (c, tag) in CONDS.items():
        out["conds"][name] = {"c": c, "tag": tag, **init_stats(Z, c), "history": history_stats(tag)}
        hist_rel = out["conds"][name]["history"]["init_rel_err"]
        assert abs(out["conds"][name]["rel_err"] - hist_rel) < 1e-3 * hist_rel, (name, hist_rel)  # 予備実験と同じ初期値
    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=1, ensure_ascii=False)
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
