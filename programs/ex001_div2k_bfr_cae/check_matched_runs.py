"""order_006（Train/Test BER 一致条件）の全 run について，BER の適用・2 手法間の乱数系列の対応・設定の整合を検査する CLI．

検査内容（Train BER ごと，seed ごと）:
    - 2 項 XOR（bfr_cae_fixed_xor）と 1 項 XOR（bfr_cae_fixed_flip_xor）が 100 エポックまで学習済みで，非有限値を含まない．
    - 学習・検証の BER（log の train_ber / val_ber）が Train BER に一致し，学習時の反転ビットの割合が Train BER に近い．
    - 2 手法でエポックごとの入力画素値の総和（train_fp_data）と反転ビット数（train_fp_mask_ones）が一致する．
    - 2 手法で学習前（エポック 0）の検証 MSE（クリーン，反転後）が一致する（同じ初期重みと検証マスク）．
    - 設定（config.json）が手法固有の項目を除いて一致し，Train BER = 0.1 の run（order_005 の B / D）とも同一の設定である．
    - Kodak 評価（epoch100 と best）が存在し，使用チェックポイント，mask_seed，Test BER の一覧が想定どおりである．
結果は outputs/ex0013_div2k_bfr_cae_ber_matched/matched_runs_check.json に保存する．

実行例:
    python programs/ex001_div2k_bfr_cae/check_matched_runs.py
"""

import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import PROJECT_ROOT  # noqa: E402
from evaluate import DEFAULT_BER_LIST  # noqa: E402

OUT_006 = PROJECT_ROOT / "outputs" / "ex0013_div2k_bfr_cae_ber_matched"
OUT_005 = PROJECT_ROOT / "outputs" / "ex0012_div2k_bfr_cae_obj_bsc"
METHODS = ["bfr_cae_fixed_xor", "bfr_cae_fixed_flip_xor"]
TRAIN_BERS = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1]
SEEDS = [0, 1, 2]
EPOCHS = 100
BITS_PER_EPOCH = 800 * 128 * 16 * 16  # 学習画像 800 枚 x 潜在 (128, 16, 16)（パッチ 128）
METHOD_KEYS = {"method", "objective", "bsc_grad", "git", "run_history", "device"}  # 手法・実行環境に固有の項目
EVAL_FILES = {"epoch100": "eval_kodak_epoch100.json", "best": "eval_kodak_best_ep100.json"}


def run_dir(method, ber, seed):
    """run ディレクトリを返す（Train BER = 0.1 は order_005 の run を参照する）．

    Args:
        method (str): 手法名．
        ber (float): Train BER．
        seed (int): seed．
    Returns:
        Path: run ディレクトリ．
    """
    root = OUT_005 if math.isclose(ber, 0.1) else OUT_006
    return root / method / f"lc128_lr0.0001_ber{ber:g}_bs32" / str(seed)


def load_run(d):
    """run の log.json と config.json を読み込む（無ければ None）．

    Args:
        d (Path): run ディレクトリ．
    Returns:
        tuple[dict | None, dict | None]: log，config．
    """
    if not (d / "log.json").exists():
        return None, None
    return json.load(open(d / "log.json")), json.load(open(d / "config.json"))


def check_single(log, cfg, ber):
    """1 run の BER の適用，学習の完了，非有限値を検査する．

    Args:
        log (dict): log.json の内容．
        cfg (dict): config.json の内容．
        ber (float): Train BER．
    Returns:
        dict[str, bool | float | int]: 検査結果と要約値．
    """
    flat = [v for vs in log.values() for v in vs if isinstance(v, float)]
    ratios = [n / BITS_PER_EPOCH for n in log["train_fp_mask_ones"][1:]]
    return {
        "epochs": log["epoch"][-1],
        "complete": log["epoch"][-1] == EPOCHS,
        "finite": all(math.isfinite(v) for v in flat),
        "train_ber_ok": all(math.isclose(b, ber) for b in log["train_ber"][1:]),
        "val_ber_ok": all(math.isclose(b, ber) for b in log["val_ber"]),
        "config_ber_ok": math.isclose(cfg["train_ber_max"], ber),
        "mask_ratio_mean": sum(ratios) / len(ratios),
        "mask_ratio_ok": all(abs(r - ber) < 0.001 for r in ratios),
        "best_epoch": min(range(len(log["val_loss"])), key=log["val_loss"].__getitem__),
        "train_time_min": sum(log["time_sec"]) / 60,
        "git_commit": cfg["git"]["commit"],
        "dirty_files": cfg["git"]["dirty_files"],
    }


def check_eval(d, ber):
    """Kodak 評価ファイルの存在と内容を検査する．

    Args:
        d (Path): run ディレクトリ．
        ber (float): Train BER．
    Returns:
        dict[str, dict]: 評価ラベルごとの検査結果．
    """
    out = {}
    for label, name in EVAL_FILES.items():
        path = d / name
        if not path.exists():
            out[label] = {"exists": False}
            continue
        ev = json.load(open(path))
        bers = [r["ber"] for r in ev["results"]]
        out[label] = {
            "exists": True,
            "checkpoint_epoch": ev["checkpoint"]["epoch"],
            "checkpoint_ok": ev["checkpoint"]["epoch"] == EPOCHS if label == "epoch100"
            else ev["checkpoint"]["which"] == "best",
            "mask_seed_ok": ev["mask_seed"] == 0,
            "ber_list_ok": bers == DEFAULT_BER_LIST and any(math.isclose(b, ber) for b in bers),
            "train_ber_ok": math.isclose(ev["train_config"]["train_ber_max"], ber),
            "finite": all(math.isfinite(r[k]) for r in ev["results"] for k in ("mse", "psnr", "ssim", "ms_ssim")),
        }
    return out


def check_pair(logs, cfgs):
    """同一 seed・同一 Train BER の 2 手法について，乱数系列と設定の一致を検査する．

    Args:
        logs (list[dict]): 2 手法の log．
        cfgs (list[dict]): 2 手法の config．
    Returns:
        dict[str, bool]: 検査結果．
    """
    a, b = logs
    common = [{k: v for k, v in c.items() if k not in METHOD_KEYS} for c in cfgs]
    return {
        "fp_data_equal": a["train_fp_data"] == b["train_fp_data"],
        "fp_mask_ones_equal": a["train_fp_mask_ones"] == b["train_fp_mask_ones"],
        "initial_val_equal": a["val_mse_clean"][0] == b["val_mse_clean"][0]
        and a["val_mse_flip"][0] == b["val_mse_flip"][0],
        "config_equal_except_method": common[0] == common[1],
    }


def common_config(cfg):
    """Train BER と手法固有の項目を除いた設定（Train BER 間の設定の一致確認用）．"""
    return {k: v for k, v in cfg.items() if k not in METHOD_KEYS | {"train_ber_max", "seed"}}


def main():
    """全 Train BER x seed を検査し，結果を JSON に保存して要約を表示する．"""
    report, ref_cfg, all_ok = {"runs": [], "pairs": []}, {}, True
    for ber in TRAIN_BERS:
        for seed in SEEDS:
            logs, cfgs = [], []
            for method in METHODS:
                d = run_dir(method, ber, seed)
                log, cfg = load_run(d)
                if log is None:
                    report["runs"].append({"method": method, "ber": ber, "seed": seed, "dir": str(d), "exists": False})
                    all_ok = False
                    continue
                res = {"method": method, "ber": ber, "seed": seed, "dir": str(d.relative_to(PROJECT_ROOT)),
                       "exists": True, **check_single(log, cfg, ber), "eval": check_eval(d, ber)}
                ref = ref_cfg.setdefault(method, common_config(cfg))
                res["config_equal_across_ber"] = common_config(cfg) == ref
                report["runs"].append(res)
                logs.append(log)
                cfgs.append(cfg)
            if len(logs) == 2:
                report["pairs"].append({"ber": ber, "seed": seed, **check_pair(logs, cfgs)})
    bool_keys = ["complete", "finite", "train_ber_ok", "val_ber_ok", "config_ber_ok", "mask_ratio_ok",
                 "config_equal_across_ber"]
    for r in report["runs"]:
        ok = r["exists"] and all(r[k] for k in bool_keys) and all(
            e.get("exists") and all(v for k, v in e.items() if k.endswith("_ok") or k == "finite")
            for e in r["eval"].values())
        r["all_ok"] = bool(ok)
        all_ok &= bool(ok)
    for p in report["pairs"]:
        p["all_ok"] = all(v for k, v in p.items() if k not in ("ber", "seed", "all_ok"))
        all_ok &= p["all_ok"]
    report["summary"] = {
        "num_runs_found": sum(r["exists"] for r in report["runs"]),
        "num_runs_ok": sum(r.get("all_ok", False) for r in report["runs"]),
        "num_pairs_ok": sum(p["all_ok"] for p in report["pairs"]),
        "num_pairs_expected": len(TRAIN_BERS) * len(SEEDS),
        "git_commits": sorted({r["git_commit"] for r in report["runs"] if r["exists"]}),
        "dirty_files": sorted({f for r in report["runs"] if r["exists"] for f in r["dirty_files"]}),
        "all_ok": bool(all_ok),
    }
    with open(OUT_006 / "matched_runs_check.json", "w") as f:
        json.dump(report, f, indent=4, ensure_ascii=False)
    for r in report["runs"]:
        if not r.get("all_ok"):
            print("NG run:", {k: v for k, v in r.items() if k not in ("dirty_files",)})
    for p in report["pairs"]:
        if not p["all_ok"]:
            print("NG pair:", p)
    print(json.dumps(report["summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
