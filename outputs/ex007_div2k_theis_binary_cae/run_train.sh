#!/bin/bash
# order_022：Theis 構造の二値 CAE（C = 128，64，32，16 × seed 0，1，2）の学習．
# 試走で並列数 1（0.0385 秒/更新）が並列数 3（各 0.155 秒/更新）より速かったため，並列数 1 で順に学習する．
# 中断した場合は同じコマンドで再開する（finished.json がある条件は飛ばす）．
cd "$(dirname "$0")/../.." || exit 1
.venv_pytorch/bin/python programs/ex007_div2k_theis_binary_cae/train.py --parallel 1 \
    >> outputs/ex007_div2k_theis_binary_cae/train_run.log 2>> outputs/ex007_div2k_theis_binary_cae/train_tqdm.out
