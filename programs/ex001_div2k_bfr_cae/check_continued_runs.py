"""order_007（100 → 200 エポックの継続学習）の全 run について，再開の正しさ・BER の適用・評価条件の一致を検査する CLI．

検査内容（Train BER ごと，手法ごと，seed ごと）:
    - 200 エポックまで学習済みで，ログが非有限値を含まない．
    - ログのエポック 0〜100 が複製した 100 エポック時点のログ（log_ep100.json）と完全に一致する（履歴の引き継ぎ）．
    - config.json の run_history の最後が「200 エポックを要求し，エポック 100 から再開」であり，再開が 1 回のみである．
    - 学習・検証の BER が Train BER に一致し，反転ビットの割合が Train BER に近い．
    - checkpoint_epoch100 / 150 / 200 が該当エポックのチェックポイントであり，100 エポック時点の保存用ファイルが元と一致する．
    - Kodak 評価（epoch100，epoch150，epoch200，best_ep200）が存在し，mask_seed，Test BER の一覧，使用チェックポイントが想定どおりである．
    - epoch100 の評価が order_006 / order_005 の元の評価と一致する（同一評価条件の確認）．
    - 2 手法でエポックごとの入力画素値の総和と反転ビット数が 200 エポックまで一致する．
    - 複製元（ex0012，ex0013）の全ファイルが継続学習の開始前と同一である．
結果は outputs/ex0014_div2k_bfr_cae_ep200/continued_runs_check.json に保存する．

実行例:
    python programs/ex001_div2k_bfr_cae/check_continued_runs.py
"""

import json
import math
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_matched_runs import BITS_PER_EPOCH  # noqa: E402
from evaluate import DEFAULT_BER_LIST  # noqa: E402
from prepare_continuation import (METHODS, OUT_007, SEEDS, TRAIN_BERS, run_subdir, sha256,  # noqa: E402
                                  verify_seeded)

EPOCHS, SOURCE_EPOCH = 200, 100
EVAL_FILES = {"epoch100": ("eval_kodak_epoch100.json", 100), "epoch150": ("eval_kodak_epoch150.json", 150),
              "epoch200": ("eval_kodak_epoch200.json", 200), "best_ep200": ("eval_kodak_best_ep200.json", None)}
METRICS = ("mse", "psnr", "ssim", "ms_ssim")


def check_log(d, ber):
    """ログの完了・引き継ぎ・BER の適用・再開履歴を検査する．

    Args:
        d (Path): run ディレクトリ．
        ber (float): Train BER．
    Returns:
        dict: 検査結果と要約値．
    """
    log, old = json.load(open(d / "log.json")), json.load(open(d / "log_ep100.json"))
    hist = json.load(open(d / "config.json"))["run_history"]
    ratios = [n / BITS_PER_EPOCH for n in log["train_fp_mask_ones"][1:]]
    val = log["val_loss"]
    best_ep = min(range(len(val)), key=val.__getitem__)
    return {
        "epochs": log["epoch"][-1],
        "complete": log["epoch"] == list(range(EPOCHS + 1)),
        "finite": all(math.isfinite(v) for vs in log.values() for v in vs if isinstance(v, float)),
        "prefix_equal": all(log[k][:SOURCE_EPOCH + 1] == old[k] for k in old),
        "history_ok": hist[-1]["requested_epochs"] == EPOCHS and hist[-1]["resumed_from_epoch"] == SOURCE_EPOCH
        and sum(h["resumed_from_epoch"] is not None and h["resumed_from_epoch"] >= SOURCE_EPOCH for h in hist) == 1,
        "train_ber_ok": all(math.isclose(b, ber) for b in log["train_ber"][1:]),
        "val_ber_ok": all(math.isclose(b, ber) for b in log["val_ber"]),
        "mask_ratio_ok": all(abs(r - ber) < 0.001 for r in ratios),
        "best_epoch": best_ep,
        "val_loss_100": val[SOURCE_EPOCH], "val_loss_150": val[150] if len(val) > 150 else None,
        "val_loss_200": val[-1], "train_time_min_101_200": sum(log["time_sec"][SOURCE_EPOCH + 1:]) / 60,
        "git_commit": hist[-1]["git"]["commit"], "dirty_files": hist[-1]["git"]["dirty_files"],
    }


def check_checkpoints(d):
    """エポック別チェックポイントのエポックを検査する．"""
    out = {}
    for ep in (100, 150, 200):
        p = d / f"checkpoint_epoch{ep:03d}.pth"
        out[f"ckpt{ep}_ok"] = p.exists() and torch.load(p, map_location="cpu", weights_only=False)["epoch"] == ep
    return out


def check_eval(d, ber, source_dir):
    """Kodak 評価ファイルの存在・条件を検査し，epoch100 を元の評価と照合する．

    Args:
        d (Path): run ディレクトリ．
        ber (float): Train BER．
        source_dir (Path): 複製元の run ディレクトリ．
    Returns:
        dict[str, dict]: 評価ラベルごとの検査結果．
    """
    out = {}
    for label, (name, ep) in EVAL_FILES.items():
        if not (d / name).exists():
            out[label] = {"exists": False}
            continue
        ev = json.load(open(d / name))
        bers = [r["ber"] for r in ev["results"]]
        res = {
            "exists": True, "checkpoint_epoch": ev["checkpoint"]["epoch"],
            "checkpoint_ok": ev["checkpoint"]["epoch"] == ep if ep is not None else ev["checkpoint"]["which"] == "best",
            "mask_seed_ok": ev["mask_seed"] == 0,
            "ber_list_ok": bers == DEFAULT_BER_LIST,
            "train_ber_ok": math.isclose(ev["train_config"]["train_ber_max"], ber),
            "finite": all(math.isfinite(r[k]) for r in ev["results"] for k in METRICS),
        }
        if label == "epoch100":
            ref = json.load(open(source_dir / "eval_kodak_epoch100.json"))["results"]
            diff = max(abs(a[k] - b[k]) for a, b in zip(ev["results"], ref) for k in METRICS)
            res["max_abs_diff_vs_source"] = diff
            res["source_match_ok"] = diff < 1e-9
        out[label] = res
    return out


def check_sources(root):
    """複製元の全ファイルが継続学習の開始前に記録した SHA-256 と一致するかを検査する．

    Args:
        root (Path): ex0014 の実験ディレクトリ（source_sha256_before_order007.txt を含む）．
    Returns:
        dict: 照合したファイル数と不一致のファイル．
    """
    outputs = root.parent
    mismatch = []
    lines = (root / "source_sha256_before_order007.txt").read_text().splitlines()
    for line in lines:
        digest, rel = line.split(maxsplit=1)
        p = outputs / rel
        if not p.exists() or sha256(p) != digest:
            mismatch.append(rel)
    return {"num_files": len(lines), "mismatch": mismatch, "ok": not mismatch}


def _ok(r):
    """1 run の検査結果がすべて合格かを返す．"""
    keys = ["complete", "finite", "prefix_equal", "history_ok", "train_ber_ok", "val_ber_ok", "mask_ratio_ok",
            "snapshot_ok", "ckpt100_ok", "ckpt150_ok", "ckpt200_ok"]
    evals_ok = all(e.get("exists") and all(v for k, v in e.items() if k.endswith("_ok") or k == "finite")
                   for e in r["eval"].values())
    return all(r[k] for k in keys) and evals_ok


def main():
    """全 run を検査し，結果を JSON に保存して要約を表示する．"""
    report, all_ok = {"runs": [], "pairs": []}, True
    for ber in TRAIN_BERS:
        for seed in SEEDS:
            logs = []
            for method in METHODS:
                d = OUT_007 / run_subdir(method, ber, seed)
                rec = json.load(open(d / "seeded_from.json"))
                src = Path(rec["source_dir"])
                try:
                    verify_seeded(src, d)
                    snapshot_ok = True
                except RuntimeError:
                    snapshot_ok = False
                r = {"method": method, "ber": ber, "seed": seed, "dir": str(d.relative_to(OUT_007.parent.parent)),
                     "source_dir": str(src), **check_log(d, ber), "snapshot_ok": snapshot_ok,
                     **check_checkpoints(d), "eval": check_eval(d, ber, src)}
                r["all_ok"] = bool(_ok(r))
                all_ok &= r["all_ok"]
                report["runs"].append(r)
                logs.append(json.load(open(d / "log.json")))
            a, b = logs
            p = {"ber": ber, "seed": seed, "fp_data_equal": a["train_fp_data"] == b["train_fp_data"],
                 "fp_mask_ones_equal": a["train_fp_mask_ones"] == b["train_fp_mask_ones"]}
            p["all_ok"] = p["fp_data_equal"] and p["fp_mask_ones_equal"]
            all_ok &= p["all_ok"]
            report["pairs"].append(p)
    report["sources"] = check_sources(OUT_007)
    all_ok &= report["sources"]["ok"]
    report["summary"] = {
        "num_runs_ok": sum(r["all_ok"] for r in report["runs"]), "num_runs_expected": len(report["runs"]),
        "num_pairs_ok": sum(p["all_ok"] for p in report["pairs"]), "num_pairs_expected": len(report["pairs"]),
        "sources_unchanged": report["sources"]["ok"],
        "max_epoch100_eval_diff": max(r["eval"]["epoch100"].get("max_abs_diff_vs_source", float("nan"))
                                      for r in report["runs"]),
        "git_commits": sorted({r["git_commit"] for r in report["runs"]}),
        "dirty_files": sorted({f for r in report["runs"] for f in r["dirty_files"]}),
        "all_ok": bool(all_ok),
    }
    with open(OUT_007 / "continued_runs_check.json", "w") as f:
        json.dump(report, f, indent=4, ensure_ascii=False)
    for r in report["runs"]:
        if not r["all_ok"]:
            print("NG run:", r["method"], r["ber"], r["seed"],
                  {k: v for k, v in r.items() if isinstance(v, bool) and not v})
    print(json.dumps(report["summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
