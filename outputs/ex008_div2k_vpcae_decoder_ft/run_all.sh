#!/bin/bash
# order_030：order_028 の学習と評価の終了を待ち，試走 → Decoder の追加学習 → Kodak24 の評価を行う．
# 中断した場合は同じコマンドで再開する（checkpoint.pth から続ける．finished.json があれば学習を飛ばす）．
cd "$(dirname "$0")/../.." || exit 1
O=outputs/ex008_div2k_vpcae_decoder_ft
P=programs/ex008_div2k_vpcae_decoder_ft
while pgrep -f "^/bin/bash outputs/ex007_div2k_theis_binary_cae/run_train_add.sh" > /dev/null; do sleep 30; done
.venv_pytorch/bin/python $P/train.py --trial 500 >> $O/trial.log 2>> $O/trial_tqdm.out || exit 1
.venv_pytorch/bin/python $P/train.py >> $O/train_run.log 2>> $O/train_tqdm.out || exit 1
.venv_pytorch/bin/python $P/evaluate.py >> $O/evaluate.log 2>> $O/evaluate_tqdm.out || exit 1
