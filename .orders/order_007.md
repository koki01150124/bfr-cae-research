# order_007：BFR-CAEの200エポック継続学習

## 目的

order_006で実施したTrain BER=0.01〜0.10の全条件について，100エポックから200エポックまで継続学習し，収束状況と1項・2項損失の性能差の変化を評価する．

## 実験条件

- 比較手法：`bfr_cae_fixed_xor`，`bfr_cae_fixed_flip_xor`
- Train BER：0.01〜0.10（0.01刻み）
- Validation BER：Train BERと一致
- Test BER：0.00〜0.10（0.01刻み）
- Seed：0，1，2
- 学習エポック：100から200まで継続
- Optimizer，Scheduler，データセット，モデル構造，損失関数，その他の条件：order_006から変更しない
- Kodak 24枚による評価を実施する

## 実装・実行上の要件

1. order_006の60 runについて，100エポック時点のチェックポイントから再開する．
2. Optimizer，Scheduler，乱数状態を可能な限り復元する．復元できない状態があれば明記する．
3. 既存の100エポックのチェックポイント，ログ，評価結果，図表を保持し，上書きしない．
4. Train BER=0.10の6 runは，order_005で作成された既存runを利用する．
5. 正常終了したrunの再実行を避け，中断後も安全に再開できるようにする．
6. 研究室PCのCPU，GPU，メモリを考慮して並列数を決定する．
7. Gitのcommit・pushは自動で実行しない．

## 評価

100，150，200エポックについて，可能な範囲で同一評価条件の比較を行う．

- KodakのPSNR，SSIM，MS-SSIM，MSE
- Train BER=Test BERでの1項と2項の比較
- Test BERスイープとTrain BER×Test BERヒートマップ
- Test BER=0のクリーン画質
- 学習損失・Validation損失・学習率の推移
- 各runのbest epochと収束状況

既存の100エポックの結果との比較では，評価マスクやseedの条件を一致させる．

## 考察

- 100→200エポックによって画質がどの程度改善するか．
- 1項損失と2項損失の性能差が変化するか．
- 低BER領域での1項損失の優位性が維持されるか．
- 1項損失のBER特化現象が維持されるか．
- 2項損失のPSNRの非単調性が変化するか．
- 200エポック時点でValidation損失がどの程度改善し続けているか．

## 成果物

- 200エポックまでのチェックポイントと評価結果
- 100エポックと200エポックの比較図表
- `.reports/report_007.md`

実験条件の変更や新規手法の追加は行わず，既存実験の継続学習と評価に集中すること．
---

## AIエディタによる解釈（作業開始時に追記）

- 学習コード（`train.py`，`model.py`，`data.py`，`evaluate.py`）はコミット `4daf39e` の状態から変更しない．`train.py` は `last_checkpoint.pth` から重み，Adam，ReduceLROnPlateau，乱数状態（torch，CUDA，DataLoader のシャッフル用 generator，BER 抽出用 NumPy 乱数，学習用反転マスクの専用 generator）を復元して再開でき，ログのエポック 0〜100 も引き継ぐため，`--epochs 200` で継続学習する．DataLoader のワーカー（num_workers = 8）内部の乱数状態は保存されていないため，再開後のランダムクロップ・反転の実現値は 200 エポックを中断なく学習した場合と一致しない．これは復元できない状態として明記する．
- 元の run をその場で継続すると，`last_checkpoint.pth`，`best_model.pth`，`log.json`，`config.json` が上書きされる．100 エポック時点の成果物を保持するため，60 run（Train BER 0.01〜0.09 は `ex0013`，0.10 は order_005 の `ex0012` の B / D）を新しい実験ディレクトリ `outputs/ex0014_div2k_bfr_cae_ep200/` へ複製し，複製先で継続学習する．元の `ex0012`，`ex0013` は読み取りのみとし，全ファイルの SHA-256 を継続前に記録して終了後に照合する．複製先にも 100 エポック時点の `checkpoint_epoch100.pth`，`best_model_ep100.pth`，`log_ep100.json`，`config_ep100.json` を残す．
- 150 と 200 エポックのチェックポイントを `checkpoint_epoch150.pth`，`checkpoint_epoch200.pth` として保存する．再開・スキップは `train.py` の既存機能（200 エポック学習済みならスキップ，未満なら最後のチェックポイントから再開）と複製の照合（`seeded_from.json`）で担保する．
- Kodak 評価は order_006 と同じ条件（24 枚，mask_seed = 0，Test BER 0.00〜0.10）で，100（複製したチェックポイントを再評価し元の評価との一致を確認），150，200 エポックと，200 エポックまでの DIV2K Validation 損失に基づく best（補助）を評価する．主結果は 200 エポックとする．CAE の基準線は継続学習せず，order_004 の 100 エポックの固定モデルを用いる．
- 並列数は order_006 の実測（RTX 3090，RAM 31 GB．並列数 3 が最大の処理量，6 は RAM 不足で異常終了）に基づき 3 とする．
