#!/bin/bash
# order_013 の本実験：パターン学習（N = 100,000，V × 1/8，A ランダム，推論の初期値ランダム）→ 補助条件（V × 2/128，λ' = 0）→ 評価
set -e
cd "$(dirname "$0")/../.."
P=".venv_pytorch/bin/python -u programs/ex002_div2k_ae_binary_pattern"
$P/patterns.py --tag main --n-train 100000 --v-scale 0.125 --a-init bernoulli --infer-init bernoulli
$P/patterns.py --tag main_v0.0156 --n-train 100000 --v-scale 0.015625 --a-init bernoulli --infer-init bernoulli --lambda-primes 0
$P/evaluate.py --tag main --extra main_v0.0156:0
