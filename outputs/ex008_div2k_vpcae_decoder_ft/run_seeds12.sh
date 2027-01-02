#!/bin/bash
# order_030（追加）：seed 1，2 の Decoder の追加学習と Kodak24 の評価を，seed ごとに順に行う．条件は seed 0 と同じ．
# 中断した場合は同じコマンドで再開する（checkpoint.pth から続ける．finished.json があれば学習を飛ばす）．
cd "$(dirname "$0")/../.." || exit 1
O=outputs/ex008_div2k_vpcae_decoder_ft
P=programs/ex008_div2k_vpcae_decoder_ft
for s in 1 2; do
  .venv_pytorch/bin/python $P/train.py --seeds $s >> $O/train_run_seed$s.log 2>> $O/train_tqdm_seed$s.out || exit 1
  .venv_pytorch/bin/python $P/evaluate.py --seed $s >> $O/evaluate_seed$s.log 2>> $O/evaluate_tqdm_seed$s.out || exit 1
done
