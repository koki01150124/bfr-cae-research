#!/bin/bash
# order_007 の継続学習：prepare_continuation.py で複製した 100 エポックの run を 200 エポックまで学習する（並列数 3）．
# train.py は last_checkpoint.pth から再開し，200 エポック学習済みの run はスキップするため，中断後も再実行で続きから再開できる．
# 途中で止まっても一致 BER の曲線を粗く描けるよう，BER を広く散らした順に実行する．
cd "$(dirname "$0")/../.."
O=outputs/ex0014_div2k_bfr_cae_ep200
for b in 0.05 0.01 0.1 0.03 0.07 0.02 0.04 0.06 0.08 0.09; do
    .venv_pytorch/bin/python programs/ex001_div2k_bfr_cae/train.py --config $O/order007_config.json \
        --output-root $O --train-ber-max $b --parallel 3 --save-epochs 150 200 \
        >> $O/order007_ber${b}_train.log 2>> $O/order007_ber${b}_train.err
done
echo "all done $(date)" > $O/order007_train_done.txt
