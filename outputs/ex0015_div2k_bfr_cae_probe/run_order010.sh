#!/bin/bash
# order_010 の P2 と P3．P2（検出器の学習と評価）は並列数 2 で幅 64 の 6 run，その後に補助として幅 128 の seed 0（2 run）を実行する．
# P3 は P1（probe_reencode.py）の終了を待ってから実行する（GPU の競合を減らすため）．
cd "$(dirname "$0")/../.."
O=outputs/ex0015_div2k_bfr_cae_probe
PY=.venv_pytorch/bin/python
( $PY programs/ex001_div2k_bfr_cae/flip_detector.py --parallel 2 > $O/p2_run.log 2> $O/p2_run.err
  $PY programs/ex001_div2k_bfr_cae/flip_detector.py --width 128 --seeds 0 --parallel 2 >> $O/p2_run.log 2>> $O/p2_run.err
  echo "p2 done $(date)" > $O/p2_done.txt ) &
( while pgrep -f probe_reencode.py > /dev/null; do sleep 60; done
  echo "p1 done $(date)" > $O/p1_done.txt
  $PY programs/ex001_div2k_bfr_cae/probe_single_flip.py > $O/p3_run.log 2> $O/p3_run.err
  echo "p3 done $(date)" > $O/p3_done.txt ) &
wait
