#!/bin/bash
# order_028：二値 CAE の追加のビットレート（C = 96（1.5 bpp），48（0.75 bpp） × seed 0，1，2）の学習と，VP-CAE を含む評価．
# 条件は order_022（run_train.sh）と同じ．中断した場合は同じコマンドで再開する（finished.json がある条件は飛ばす）．
cd "$(dirname "$0")/../.." || exit 1
O=outputs/ex007_div2k_theis_binary_cae
P=programs/ex007_div2k_theis_binary_cae
.venv_pytorch/bin/python $P/train.py --parallel 1 --channels 96 48 >> $O/train_run_add.log 2>> $O/train_tqdm_add.out || exit 1
.venv_pytorch/bin/python $P/evaluate.py --part all --dts 96 48 >> $O/evaluate_add.log 2>> $O/evaluate_add_tqdm.out
