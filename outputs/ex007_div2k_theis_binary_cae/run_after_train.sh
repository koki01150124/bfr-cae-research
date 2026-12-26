#!/bin/bash
# order_022：二値 CAE の学習が 1 条件終わるごとに Kodak24 で評価し，図を作り直す（30 分ごとに確認）．
# 12 条件（C = 128，64，32，16 × seed 0，1，2）の全てが学習・評価済み（または学習の失敗）になったら終了する．
cd "$(dirname "$0")/../.." || exit 1
O=outputs/ex007_div2k_theis_binary_cae
while true; do
    .venv_pytorch/bin/python programs/ex007_div2k_theis_binary_cae/evaluate.py --part binary >> $O/evaluate_binary.log 2>> $O/evaluate_binary_tqdm.out
    .venv_pytorch/bin/python programs/ex007_div2k_theis_binary_cae/figures.py >> $O/figures.log 2>&1
    n=0
    for c in 128 64 32 16; do for s in 0 1 2; do
        d=$O/binary_cae/C${c}_lr0.0001_bs32/$s
        if [ -f $d/kodak/summary.json ] || [ -f $d/failed.json ]; then n=$((n+1)); fi
    done; done
    echo "[$(date '+%F %T')] 評価済みまたは失敗: $n / 12" >> $O/evaluate_binary.log
    [ $n -ge 12 ] && break
    sleep 1800
done
echo "[$(date '+%F %T')] 全条件の評価が終了" >> $O/evaluate_binary.log
