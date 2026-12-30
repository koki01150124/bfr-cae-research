"""order_022：二値 CAE の最後の重み（final_model.pth，主の結果）と検証 PSNR が最高の重み（best_model.pth）を Kodak24 で比べる．

evaluate.py の関数を用い，best_model.pth の評価を {run}/kodak_best/ に保存する（kodak/ の主の結果は変更しない）．
学習が終わった条件だけを対象とし，VP-CAE と画像ごとに比べた結果もあわせて出力する．

実行例:
    .venv_pytorch/bin/python programs/ex007_div2k_theis_binary_cae/evaluate_best.py [--rd6]
--rd6（order_028）を付けると，0.75，1.5 bpp を加えた 6 点の表を figures/rd6/ に保存する．
"""

import argparse
import json
import multiprocessing as mp

import pandas as pd

import evaluate as ev

METRICS = ["psnr", "ssim", "msssim"]


def evaluate_best(rd, c, seed, kodak, pool):
    """best_model.pth を評価する（評価済みなら読み込む）．

    Args:
        rd (Path): 学習の保存先．
        c (int): C．
        seed (int): seed．
        kodak (list): Kodak24．
        pool (multiprocessing.Pool): 指標の計算用．
    Returns:
        pd.DataFrame: 画像ごとの指標．
    """
    path = rd / "kodak_best" / "per_image.csv"
    if not path.exists():
        codec = ev.BinaryCodec(rd / "best_model.pth", c, seed)
        df = ev.evaluate_kodak(codec, rd, kodak, pool, False, sub="kodak_best")
        info = {"method": "binary_cae", "latent_channels": c, "seed": seed, "weights": "best_model.pth"}
        json.dump(ev.summarize(df, info), open(rd / "kodak_best" / "summary.json", "w"), indent=2, ensure_ascii=False)
    return pd.read_csv(path)


def main():
    """学習が終わった全条件で，最後の重み・最高の重み・VP-CAE を比べる表を作る．"""
    p = argparse.ArgumentParser()
    p.add_argument("--rd6", action="store_true", help="0.75，1.5 bpp を加えた 6 点の表を figures/rd6/ に保存する")
    rd6 = p.parse_args().rd6
    channels = sorted([*ev.DTS, 48, 96]) if rd6 else ev.DTS
    out = ev.OUTPUT_ROOT / "figures" / ("rd6" if rd6 else "")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with mp.get_context("fork").Pool(ev.METRIC_PROCS) as pool:
        ev.set_precision(False)
        kodak = ev.d3.load_kodak()
        for c in channels:
            for seed in ev.SEEDS:
                rd = ev.run_dir(c, 1e-4, 32, seed)
                if not (rd / "finished.json").exists():
                    continue
                best = evaluate_best(rd, c, seed, kodak, pool)
                final = pd.read_csv(rd / "kodak" / "per_image.csv")
                vp = pd.read_csv(ev.vp_dir(c, seed) / "kodak" / "per_image.csv")
                assert list(final.image) == list(vp.image) == list(best.image)
                row = {"C": c, "seed": seed}
                for m in METRICS:
                    row |= {f"final_{m}": final[m].mean(), f"best_{m}": best[m].mean(), f"vp_{m}": vp[m].mean(),
                            f"wins_final_vs_vp_{m}": int((final[m] > vp[m]).sum())}
                rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(out / "table_final_vs_best.csv", index=False)
    print(table.round(4).T.to_string())
    print(table.groupby("C").agg(["mean", "std"]).filter(regex="final_|best_").round(4).T.to_string())


if __name__ == "__main__":
    main()
