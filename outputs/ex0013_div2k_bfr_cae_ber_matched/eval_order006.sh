#!/bin/bash
# order_006 の Kodak 評価：100 エポックの学習を終えた run から順に，epoch100（last）と best を BER 0.00〜0.10 で評価する．
# 学習（run_order006.sh）と並行して 10 分ごとに走査し，学習がすべて終わり未評価の run が無くなったら終了する．
cd "$(dirname "$0")/../.."
O=outputs/ex0013_div2k_bfr_cae_ber_matched
PY=.venv_pytorch/bin/python
finished() { $PY -c "import json,sys; sys.exit(0 if len(json.load(open('$1/log.json'))['epoch']) == 101 else 1)" 2>/dev/null; }
while true; do
    pending=0
    for d in $O/*/lc128_*/[0-9]; do
        [ -f $d/eval_kodak_epoch100.json ] && [ -f $d/eval_kodak_best_ep100.json ] && continue
        if ! finished $d; then pending=1; continue; fi
        [ -f $d/eval_kodak_epoch100.json ] || $PY programs/ex001_div2k_bfr_cae/evaluate.py --run-dir $d --which last \
            --out-name eval_kodak_epoch100.json > $d/eval_epoch100.log 2>&1
        [ -f $d/eval_kodak_best_ep100.json ] || $PY programs/ex001_div2k_bfr_cae/evaluate.py --run-dir $d --which best \
            --out-name eval_kodak_best_ep100.json > $d/eval_best.log 2>&1
    done
    if [ -f $O/order006_train_done.txt ] && [ $pending -eq 0 ]; then break; fi
    sleep 600
done
echo "eval done $(date)" > $O/order006_eval_done.txt
