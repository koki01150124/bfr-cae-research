#!/bin/bash
# order_007 の Kodak 評価（BER 0.00〜0.10，mask_seed 0．order_006 と同一条件）．10 分ごとに走査する．
#   epoch100 : checkpoint_epoch100.pth（複製した 100 エポック時点．order_006 の評価の再現確認を兼ねる）
#   epoch150 / epoch200 : 継続学習で保存した checkpoint_epoch150.pth / checkpoint_epoch200.pth
#   best_ep200 : 200 エポックまでの DIV2K Validation 損失最小の best_model.pth（補助）
cd "$(dirname "$0")/../.."
O=outputs/ex0014_div2k_bfr_cae_ep200
PY=".venv_pytorch/bin/python programs/ex001_div2k_bfr_cae/evaluate.py"
finished() { .venv_pytorch/bin/python -c "import json,sys; sys.exit(0 if len(json.load(open('$1/log.json'))['epoch']) == 201 else 1)" 2>/dev/null; }
while true; do
    pending=0
    for d in $O/*/lc128_*/[0-9]; do
        [ -f $d/eval_kodak_epoch100.json ] || $PY --run-dir $d --which epoch --epoch 100 > $d/eval_epoch100.log 2>&1
        [ -f $d/eval_kodak_epoch150.json ] && [ -f $d/eval_kodak_epoch200.json ] && [ -f $d/eval_kodak_best_ep200.json ] && continue
        if ! finished $d; then pending=1; continue; fi
        [ -f $d/eval_kodak_epoch150.json ] || $PY --run-dir $d --which epoch --epoch 150 > $d/eval_epoch150.log 2>&1
        [ -f $d/eval_kodak_epoch200.json ] || $PY --run-dir $d --which epoch --epoch 200 > $d/eval_epoch200.log 2>&1
        [ -f $d/eval_kodak_best_ep200.json ] || $PY --run-dir $d --which best --out-name eval_kodak_best_ep200.json \
            > $d/eval_best_ep200.log 2>&1
    done
    if [ -f $O/order007_train_done.txt ] && [ $pending -eq 0 ]; then break; fi
    sleep 600
done
echo "eval done $(date)" > $O/order007_eval_done.txt
