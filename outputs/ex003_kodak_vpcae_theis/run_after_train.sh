#!/bin/bash
# order_016 の Step 4〜5：AE の学習（6 条件）の終了を待ち，設定の確認 → V の学習と評価 → 図と表 を順に行う．
# 設定の確認で 0.1 dB 以上よい設定が見つかった場合（終了コード 2）は，run を行わずに止める．
cd "$(dirname "$0")/../.."
OUT=outputs/ex003_kodak_vpcae_theis
P=".venv_pytorch/bin/python -u programs/ex003_kodak_vpcae_theis"
while [ "$(ls $OUT/ae_*/lr0.0001_bs32/*/finished.json 2>/dev/null | wc -l)" -lt 6 ]; do
  if ! pgrep -f "ex003_kodak_vpcae_theis/train.py" > /dev/null; then
    echo "学習のプロセスが終了したが，finished.json が 6 個そろっていない"; exit 1
  fi
  sleep 600
done
echo "[$(date)] 学習の終了を確認"
$P/vpcae.py check > $OUT/check.log 2>&1 || { echo "[$(date)] 設定の確認で停止（check.log を参照）"; exit 2; }
echo "[$(date)] 設定の確認：妥当"
$P/vpcae.py run --archs theis 3layer --seeds 0 1 2 > $OUT/run.log 2>&1 || { echo "run が失敗"; exit 3; }
echo "[$(date)] V の学習と評価が終了"
$P/figures.py > $OUT/figures.log 2>&1 || { echo "figures が失敗"; exit 4; }
echo "[$(date)] 図と表の作成が終了"
