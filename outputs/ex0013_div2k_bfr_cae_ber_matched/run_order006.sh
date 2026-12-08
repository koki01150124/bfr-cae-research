#!/bin/bash
# order_006 の本学習：Train BER ごとに 2 手法 x 3 seed（6 run）を並列数 3 で学習する．
# 途中で止まっても一致 BER の曲線を粗く描けるよう，BER を広く散らした順に実行する．
cd "$(dirname "$0")/../.."
O=outputs/ex0013_div2k_bfr_cae_ber_matched
for b in 0.05 0.01 0.09 0.03 0.07 0.02 0.04 0.06 0.08; do
    .venv_pytorch/bin/python programs/ex001_div2k_bfr_cae/train.py --config $O/order006_config.json \
        --output-root $O --train-ber-max $b --parallel 3 > $O/order006_ber${b}_train.log 2> $O/order006_ber${b}_train.err
done
echo "all done $(date)" > $O/order006_train_done.txt
