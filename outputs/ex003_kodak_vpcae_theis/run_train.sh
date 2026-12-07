#!/bin/bash
# order_016 の Step 3：AE の学習（Theis 構造と 3 層構造，D = 96，各 seed 0〜2，1,000,000 更新）を 6 並列で行う．
# 中断した場合は同じコマンドで checkpoint.pth から再開する．
cd "$(dirname "$0")/../.."
.venv_pytorch/bin/python -u programs/ex003_kodak_vpcae_theis/train.py --archs theis 3layer --seeds 0 1 2 --parallel 6
