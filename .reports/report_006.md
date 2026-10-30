# report_006：Train/Test BER 一致条件における 1 項・2 項 BFR-CAE の比較

## 1. 概要

二元対称通信路（Binary Symmetric Channel，BSC）の逆伝播を代数的 XOR に固定し，2 項損失 $`[\mathrm{MSE}(X, \hat X) + \mathrm{MSE}(X, \tilde X)]/2`$（`bfr_cae_fixed_xor`）と 1 項損失 $`\mathrm{MSE}(X, \tilde X)`$（`bfr_cae_fixed_flip_xor`）を，Train BER $`p \in \{0.01, 0.02, \dots, 0.10\}`$ の各値で個別に学習し，同じ値の Test BER で Kodak を評価した．Train BER = 0.01〜0.09 の 54 run を新規に学習し，Train BER = 0.10 は order_005 の B / D（各 3 seed）を設定の一致を確認した上で再利用した．集計対象は 10 条件 × 2 手法 × 3 seed の 60 run である．

主な結果（Kodak，100 エポック，3 seed 平均）は次のとおりである．

- 一致 BER における PSNR は両手法とも BER とともに低下し，1 項 − 2 項の seed 対応差は Train BER によって符号が変わった（+0.36 dB（$`p`$ = 0.01）から −0.30 dB（$`p`$ = 0.04））．60 run 全体では差の平均は +0.07 dB，正となった seed 対は 30 中 18 であり，PSNR では一貫した優劣は認められない．
- SSIM と MS-SSIM の一致 BER における差は 10 条件中 8 条件で 1 項が上回り（正の seed 対は SSIM で 21 / 30，MS-SSIM で 22 / 30），構造指標では 1 項がやや有利な傾向である．
- 1 項では，一致 BER の PSNR が BER = 0 の PSNR を上回る現象が Train BER ≥ 0.06 で全 seed に現れ（$`p`$ = 0.10 で +0.93 dB），Train BER ≤ 0.03 では全 seed で現れなかった．PSNR が最大となる Test BER は Train BER とともに増加し，$`p`$ ≥ 0.06 では Train BER よりやや小さい値（$`p`$ = 0.10 で平均 0.087）であった．2 項はすべての run で BER = 0 が最大であった．
- 1 項の BER = 0 の PSNR は Train BER とともに低下し（25.63 dB（$`p`$ = 0.01）から 23.42 dB（$`p`$ = 0.10）），2 項では 24.9〜25.5 dB の範囲にとどまった．$`p`$ = 0.01 の 1 項は BER = 0 でも CAE（25.41 dB）を上回った．
- 一致 BER では，2 項・1 項とも $`p`$ ≥ 0.04 で CAE 基準線（学習 BER = 0 の固定モデル）を上回り，その差は $`p`$ = 0.10 で約 1 dB である．
- 全 60 run で best epoch は 96〜100，最後の 25 エポックで Validation 損失は 2.3〜11.3 % 低下しており，100 エポック時点で未収束である．run 間のばらつきは学習率の最初の減衰時期と強く相関しており（相関係数 0.57〜0.82），2 項の一致 BER 曲線の非単調性（$`p`$ = 0.04，0.08 で高い）もこのばらつきで説明できる可能性がある．

## 2. 実験条件

| 項目 | 設定 |
| :--- | :--- |
| 比較手法 | 2 項 XOR（`bfr_cae_fixed_xor`），1 項 XOR（`bfr_cae_fixed_flip_xor`） |
| Train BER | 0.01〜0.10（0.01 刻み，10 条件，条件ごとに別モデル）．Validation BER = Train BER |
| 主評価 | Kodak 24 枚，Test BER = Train BER，100 エポックのモデル |
| 補助評価 | Test BER = 0.00〜0.10 の全スイープ，DIV2K Validation 損失に基づく best モデル |
| 基準線 | order_004 の CAE（学習 BER = 0，100 エポック，3 seed）を各 Test BER で評価した固定モデル |
| データ | DIV2K 公式 Train 800 枚（学習），公式 Validation 100 枚（検証，Scheduler，best 選択），Kodak 24 枚（学習後の評価のみ） |
| モデル | CAE，潜在チャネル 128（bpp = 2.0），パラメータ数 3,283,212 |
| 学習 | Adam（lr = 1e-4），ReduceLROnPlateau（factor = 0.3，patience = 3），勾配クリップ 1.0，バッチ 32，パッチ 128，100 エポック，seed = 0，1，2 |
| 乱数 | 学習時の反転マスクは専用の乱数生成器（シード $`= \mathrm{seed} \times 1000003 + 7919`$）．Validation マスクは `val_mask_seed = 1234`，Kodak のマスクは `mask_seed = 0` と Test BER から決まる |
| 出力先 | `outputs/ex0013_div2k_bfr_cae_ber_matched/`（Train BER = 0.10 は `outputs/ex0012_div2k_bfr_cae_obj_bsc/` を参照） |

同一 seed・同一 Train BER の 2 手法は，初期重み，画像の抽出順序と拡張，学習時の反転マスク系列が一致する．Train BER が異なる run の間では，反転マスクの系列は一致しない（同じ乱数生成器でも Bernoulli の確率が異なるため）．

## 3. 実装と変更

学習に用いた `model.py`，`data.py`，`train.py`，`evaluate.py` は order_005 と同一であり（コミット `9a18a00`，order_005 のコードスナップショットと SHA-256 が一致），学習処理の変更は行っていない．Train BER は既存の探索空間 `train_ber_max` で指定し，検証 BER も同じ値になる．追加したものは次のとおりである．

- `outputs/ex0013_div2k_bfr_cae_ber_matched/order006_config.json`：2 手法 × Train BER 0.01〜0.09 × seed 0，1，2，100 エポック．
- `run_order006.sh`：Train BER ごとに 6 run を並列数 3 で学習する．途中で停止しても一致 BER の曲線を粗く描けるよう，0.05，0.01，0.09，0.03，0.07，0.02，0.04，0.06，0.08 の順に実行した．
- `eval_order006.sh`：100 エポックに達した run から順に，`evaluate.py --which last`（`eval_kodak_epoch100.json`）と `--which best`（`eval_kodak_best_ep100.json`）を実行する．
- `tests/test_ber_matched.py`：BER の適用と 2 手法間の対応のテスト（4 章）．
- `programs/ex001_div2k_bfr_cae/check_matched_runs.py`：全 60 run の検査．学習開始後に追加したが，学習・評価の処理からは参照されない．
- `visualize_result.ipynb`：変数 `MATCHED` を指定した場合に，一致 BER の主図，seed 対応差，Train BER 別スイープ，ヒートマップ，クリーン画質，学習曲線，収束の表を出力するセルを追加した．order_005 までの設定はコメントとして残した．Train BER が複数ある場合に条件が混ざる汎用の描画は `MATCHED` 指定時に省略する．

学習開始時の Git の状態，SHA-256，ライブラリ版は `outputs/ex0013_div2k_bfr_cae_ber_matched/code_snapshot/` に保存した．学習開始時に未コミットであったのは `.orders/order_006.md` と `tests/test_ber_matched.py` のみであり，学習コードとの差分は無い（`diff_from_base.patch` は空）．Train BER = 0.10 の run は order_005 においてコミット `cb85312` と未コミットの変更で学習されたが，その変更は `9a18a00` に含まれ，コードは同一である．

## 4. テストと検証

### 4.1 単体テスト

`pytest tests` で 79 件すべてが通過した（order_005 までの 69 件と `test_ber_matched.py` の 10 件）．追加したテストの内容は次のとおりである．

- 学習・検証の BER（log の `train_ber`，`val_ber`）と `config.json` が Train BER（0.03，0.07）に一致し，学習時の反転ビットの割合が Train BER に近い．
- 検証の反転マスクは `val_mask_seed` で決まり，同じ重みなら 2 手法で検証値が一致する．
- 同一 seed・同一 Train BER（0.01，0.05）の 2 手法で，入力画素値の総和，反転ビット数，学習前の検証 MSE が一致し，目的関数の値は異なる．
- Kodak 評価の反転マスクは (mask_seed, Test BER) のみで決まり，手計算と一致する（Test BER = 0 では恒等）．
- 10 条件の run ディレクトリ名が互いに異なり，Train BER = 0.1 は order_005 のディレクトリ名と一致する．
- order_006 の設定で Train BER = 0.1 とした場合の設定が，order_005 の B / D の `config.json` と一致する（`_check_protocol` が例外を出さない）．

1 項・2 項の損失，XOR の Forward / Backward は order_005 のテスト（`test_bsc_objective.py`）が引き続き通過している．

### 4.2 スモークテストと並列数の決定

Train BER = 0.03，seed 0，学習画像 64 枚，検証画像 4 枚で 2 エポック学習し，3 エポックまで再開した．2 手法の反転ビット数はエポックごとに一致し（例：63,279，63,201，63,151，62,972），その割合は 0.030 であった．再開の履歴が `run_history` に記録され，Kodak 評価（2 枚）も正常に終了した．出力は作業用ディレクトリに保存し，本学習の出力先には残していない．

並列数 1 での 1 run は 15 秒 / エポック，DRAM 約 3.5 GB，VRAM 約 3.9 GB であった．並列数 4 では 59 秒 / エポック（run あたり 14.8 秒）と並列数 3（約 36 秒 / エポック，run あたり 12 秒）より遅く，DRAM のピークは 28.5 GB に達した．並列数 6 は子プロセスが異常終了した（メモリ不足と推定）．GPU 使用率は検証（フル解像度の DIV2K Validation）で 100 % に張り付いており，GPU が律速であったため，order_005 と同じ並列数 3 を採用した．

### 4.3 本学習の完了状況と整合の確認

54 run は 2026-10-30 01:38 から 20:55（約 19.3 時間）で完了し，Kodak 評価は 21:01 に完了した．run あたりの学習時間は 57〜67 分である．`check_matched_runs.py` による検査結果（`matched_runs_check.json`）は次のとおりである．

| 検査項目 | 結果 |
| :--- | :--- |
| 100 エポックまで学習済み，非有限値なし | 60 / 60 run |
| `train_ber`，`val_ber`，`config.json` の BER が Train BER に一致 | 60 / 60 run |
| 学習時の反転ビットの割合と Train BER の差が 0.001 未満（全エポック） | 60 / 60 run |
| Train BER と seed 以外の設定が全 Train BER で同一 | 60 / 60 run |
| Kodak 評価（epoch100，best）の存在，チェックポイント，mask_seed = 0，Test BER の一覧 | 60 / 60 run |
| 2 手法の入力画素値の総和・反転ビット数がエポックごとに一致，学習前の検証 MSE が一致，手法固有の項目以外の設定が一致 | 30 / 30 対 |

学習後も学習コードの SHA-256 は学習開始時と同一であった．

## 5. 結果

図表は `outputs/ex0013_div2k_bfr_cae_ber_matched/figures/order006_matched_ber_ep100/` に保存した．以下の値は特に断らない限り 100 エポックのモデルの Kodak 評価で，3 seed の平均 ± 標準偏差（ddof = 0）である．

### 5.1 一致 BER における画質（主結果）

![一致 BER の主図](../outputs/ex0013_div2k_bfr_cae_ber_matched/figures/order006_matched_ber_ep100/matched_ber_epoch100.png)

| Train BER = Test BER | 2 項 PSNR [dB] | 1 項 PSNR [dB] | CAE PSNR [dB] | 2 項 MS-SSIM | 1 項 MS-SSIM | CAE MS-SSIM |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.01 | 25.19 ± 0.10 | 25.55 ± 0.14 | 25.31 | 0.897 | 0.906 | 0.900 |
| 0.02 | 25.19 ± 0.19 | 25.40 ± 0.11 | 25.17 | 0.895 | 0.901 | 0.894 |
| 0.03 | 25.06 ± 0.24 | 25.20 ± 0.08 | 25.01 | 0.888 | 0.895 | 0.887 |
| 0.04 | 25.22 ± 0.10 | 24.92 ± 0.07 | 24.82 | 0.891 | 0.885 | 0.880 |
| 0.05 | 24.83 ± 0.14 | 24.91 ± 0.20 | 24.61 | 0.879 | 0.884 | 0.873 |
| 0.06 | 24.82 ± 0.37 | 24.80 ± 0.26 | 24.37 | 0.876 | 0.880 | 0.866 |
| 0.07 | 24.45 ± 0.07 | 24.73 ± 0.04 | 24.13 | 0.862 | 0.876 | 0.859 |
| 0.08 | 24.75 ± 0.21 | 24.53 ± 0.22 | 23.87 | 0.872 | 0.870 | 0.852 |
| 0.09 | 24.33 ± 0.34 | 24.46 ± 0.14 | 23.60 | 0.855 | 0.866 | 0.845 |
| 0.10 | 24.31 ± 0.22 | 24.35 ± 0.11 | 23.33 | 0.854 | 0.862 | 0.837 |

CAE の値は学習 BER = 0 の 1 つのモデル（3 seed）を各 Test BER で評価したものであり，Train/Test 一致型の値ではない．PSNR は両手法とも Train BER の増加とともに概ね低下するが，2 項は $`p`$ = 0.04 と 0.08 で前後の条件より高く，非単調である．1 項は $`p`$ = 0.04 を除き単調に低下した．一致 BER の PSNR は $`p`$ ≥ 0.04 で両手法とも CAE 基準線を上回り，$`p`$ = 0.10 では約 1 dB 高い．$`p`$ = 0.01 では 2 項が CAE を 0.12 dB 下回り，1 項は 0.24 dB 上回った．MSE$`(X, \tilde X)`$ は PSNR と同じ傾向である（主図右下）．

### 5.2 1 項 − 2 項の seed 対応差

![seed 対応差](../outputs/ex0013_div2k_bfr_cae_ber_matched/figures/order006_matched_ber_ep100/matched_paired_diff_epoch100.png)

| Train BER | ΔPSNR（一致 BER）[dB] | 正の seed 数 | ΔMS-SSIM（一致 BER） | 正の seed 数 | ΔPSNR（Test BER = 0）[dB] | 正の seed 数 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.01 | +0.36 ± 0.10 | 3 | +0.0088 | 3 | +0.39 ± 0.07 | 3 |
| 0.02 | +0.21 ± 0.18 | 3 | +0.0067 | 3 | +0.09 ± 0.19 | 2 |
| 0.03 | +0.14 ± 0.21 | 2 | +0.0069 | 3 | −0.04 ± 0.25 | 1 |
| 0.04 | −0.30 ± 0.15 | 0 | −0.0059 | 0 | −0.61 ± 0.19 | 0 |
| 0.05 | +0.08 ± 0.22 | 2 | +0.0046 | 2 | −0.25 ± 0.22 | 1 |
| 0.06 | −0.02 ± 0.52 | 1 | +0.0040 | 2 | −0.70 ± 0.50 | 0 |
| 0.07 | +0.28 ± 0.09 | 3 | +0.0146 | 3 | −0.45 ± 0.09 | 0 |
| 0.08 | −0.21 ± 0.06 | 0 | −0.0020 | 1 | −1.18 ± 0.17 | 0 |
| 0.09 | +0.13 ± 0.34 | 2 | +0.0107 | 2 | −1.09 ± 0.40 | 0 |
| 0.10 | +0.04 ± 0.11 | 2 | +0.0076 | 3 | −1.51 ± 0.33 | 0 |

差は同一 seed・同一 Train BER の 2 手法の差（1 項 − 2 項）である．一致 BER の PSNR 差は Train BER = 0.01〜0.03 で正（+0.14〜+0.36 dB）であるが，$`p`$ ≥ 0.04 では −0.30〜+0.28 dB の間で符号が交互に変わり，seed 間の標準偏差（0.06〜0.52 dB）と同程度である．30 対全体では平均 +0.07 dB，正は 18 対であった．SSIM では 21 / 30 対（平均 +0.0084），MS-SSIM では 22 / 30 対（平均 +0.0056）が正であり，MS-SSIM の平均差は 10 条件中 8 条件で正である．Test BER = 0 のクリーン画質では，$`p`$ ≥ 0.04 の全条件で 1 項が下回り，その差は Train BER とともに拡大した（$`p`$ = 0.10 で −1.51 dB）．

### 5.3 Train BER 別の Test BER スイープとヒートマップ

![Train BER 別の PSNR スイープ](../outputs/ex0013_div2k_bfr_cae_ber_matched/figures/order006_matched_ber_ep100/sweep_by_train_ber_psnr_epoch100.png)

![Train BER x Test BER の PSNR](../outputs/ex0013_div2k_bfr_cae_ber_matched/figures/order006_matched_ber_ep100/heatmap_psnr_epoch100.png)

2 項のスイープ曲線は，すべての Train BER で Test BER に対して単調に減少し，Train BER による違いは主に曲線全体の上下の平行移動として現れた（例：$`p`$ = 0.04 のモデルは全 Test BER で $`p`$ = 0.03，0.05 のモデルより高い）．Train BER が大きいほど曲線の傾きは緩やかになり，Test BER = 0.10 の PSNR は $`p`$ = 0.01 の 23.51 dB から $`p`$ = 0.08 の 24.54 dB まで上昇した．1 項のスイープ曲線は Train BER ≤ 0.02 ではほぼ単調減少，0.03 では Test BER 0.01 付近まで平坦であり，$`p`$ ≥ 0.04 では山形となって，頂点は Train BER とともに右へ移動した（$`p`$ = 0.04 では全 seed で 0.02）．ヒートマップの差（右図）では，Train BER ≤ 0.03 の行は全 Test BER で正，Train BER ≥ 0.08 の行は Test BER の小さい側で大きく負（最大 −1.51 dB）であり，Train BER = 0.07 では Test BER ≥ 0.04，0.09 では Test BER ≥ 0.07 の範囲でのみ正である．その他の指標（SSIM，MS-SSIM，MSE$`(\hat X, \tilde X)`$，ΔPSNR）のスイープは `sweep_by_train_ber_{指標}_epoch100.png` に示した．

### 5.4 クリーン画質と一致 BER での PSNR の上昇

![クリーン画質と一致 BER での挙動](../outputs/ex0013_div2k_bfr_cae_ber_matched/figures/order006_matched_ber_ep100/clean_and_shift_vs_train_ber_epoch100.png)

| Train BER | 1 項 PSNR(BER=0) | 1 項 PSNR(一致) − PSNR(0) [dB] | 正の seed 数 | 1 項 PSNR 最大の Test BER | 2 項 PSNR(BER=0) | 2 項 PSNR(一致) − PSNR(0) [dB] |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.01 | 25.63 | −0.08 | 0 | 0.000 | 25.24 | −0.05 |
| 0.02 | 25.45 | −0.05 | 0 | 0.003 | 25.36 | −0.16 |
| 0.03 | 25.27 | −0.07 | 0 | 0.007 | 25.31 | −0.25 |
| 0.04 | 24.93 | −0.01 | 1 | 0.020 | 25.54 | −0.32 |
| 0.05 | 24.91 | −0.01 | 2 | 0.027 | 25.16 | −0.33 |
| 0.06 | 24.60 | +0.20 | 3 | 0.040 | 25.30 | −0.48 |
| 0.07 | 24.45 | +0.28 | 3 | 0.050 | 24.89 | −0.45 |
| 0.08 | 24.14 | +0.39 | 3 | 0.057 | 25.32 | −0.57 |
| 0.09 | 23.84 | +0.62 | 3 | 0.073 | 24.93 | −0.60 |
| 0.10 | 23.42 | +0.93 | 3 | 0.087 | 24.93 | −0.62 |

PSNR 最大の Test BER は 3 seed の平均（評価点は 0.01 刻み）である．report_005 で $`p`$ = 0.10 に見られた「1 項で一致 BER の PSNR が BER = 0 より高い」現象は，Train BER ≥ 0.06 では全 seed で再現し，その大きさは Train BER とともに増加した．Train BER = 0.04，0.05 では差がほぼ 0（−0.01 dB）で seed により符号が異なり，Train BER ≤ 0.03 では全 seed で負（BER = 0 が最良）であった．2 項はすべての run で BER = 0 が最良であった．一致 BER における MSE$`(\hat X, \tilde X)`$ は Train BER = 0.01〜0.03 で両手法ほぼ同じ（7.5e-5〜2.7e-4）であるが，それ以上では 1 項が大きくなり，$`p`$ = 0.10 で 1 項 1.71e-3，2 項 7.22e-4 であった．1 項のモデルは BER = 0 の復元を学習の目標としないため，この値と ΔPSNR は頑健性の指標としての意味が 2 項と異なり，ΔPSNR が負であることを頑健性の向上とは解釈しない．

### 5.5 学習曲線と収束

![Validation の Flip MSE](../outputs/ex0013_div2k_bfr_cae_ber_matched/figures/order006_matched_ber_ep100/curves_by_train_ber_mse_flip.png)

![学習率の推移](../outputs/ex0013_div2k_bfr_cae_ber_matched/figures/order006_matched_ber_ep100/lr_by_train_ber.png)

全 60 run で非有限値は無く，best epoch は 96〜100 であった．エポック 75 から 100 にかけて Validation 損失は 2.3〜11.3 % 低下しており（手法・Train BER ごとの平均は 4.6〜8.6 %），100 エポック時点で改善が続いている．学習率は全 run で 1〜2 回減衰し（最終学習率 3e-5 または 9e-6），最初の減衰は 25〜80 エポック目（中央値 2 項 48，1 項 57.5）であった．最初の減衰が遅い run ほど Kodak の PSNR が高い傾向があり，相関係数は 2 項で 0.82（BER = 0）と 0.57（一致 BER），1 項で 0.58（BER = 0）と 0.77（一致 BER）であった（各 30 run）．Train/Validation の Clean MSE，Flip MSE，PSNR，MSE$`(\hat X, \tilde X)`$，勾配ノルムの曲線は `curves_by_train_ber_*.png`，run ごとの値は `convergence_by_run.csv`，`train_summary.csv` に保存した．目的関数（`curves_by_train_ber_loss.png`）は損失の定義が手法で異なるため，手法間の比較には用いない．

### 5.6 補助結果：best モデル

DIV2K Validation 損失に基づく best モデルの一致 BER の PSNR は，100 エポックのモデルとの差が最大 0.045 dB であり，1 項 − 2 項の差の符号は全 Train BER で 100 エポックと同じであり，正の seed 数も $`p`$ = 0.03（best で 3，100 エポックで 2）を除き一致した（例：+0.33 dB（$`p`$ = 0.01），−0.30 dB（$`p`$ = 0.04），+0.27 dB（$`p`$ = 0.07））．best の図表は `*_best.png`，`matched_ber_best.csv` に保存した．

### 5.7 代表画像

![Train BER = Test BER = 0.05 の復元](../outputs/ex0013_div2k_bfr_cae_ber_matched/figures/order006_matched_ber_ep100/reconstructions/train_test_ber0.05/reconstructions.png)

order_003 で選定した kodim06 と kodim20 について，seed 0，Train BER = Test BER = 0.02，0.05，0.10 の 2 手法の復元を，評価と同一の反転マスクで `reconstructions/train_test_ber{p}/` に保存した．各図の PSNR は評価 JSON の値と全パネルで一致した．Train BER = 0.05 では，kodim20 で 2 項の PSNR が BER = 0 の 26.07 dB から 25.35 dB に低下したのに対し，1 項は 26.02 dB から 26.10 dB とわずかに上昇しており，5.4 節の傾向と整合する．

## 6. 考察

一致 BER の PSNR において，1 項と 2 項の差は Train BER = 0.01〜0.03 では 1 項が一貫して高いが，それ以上の Train BER では seed 間のばらつきと同程度であり，100 エポック時点で PSNR の優劣を決めることはできない．一方，SSIM と MS-SSIM では 1 項がやや高い傾向が広い範囲で見られ，order_005 の BER = 0.10 での傾向（D が B を SSIM / MS-SSIM で上回る）と整合する．

2 項の一致 BER 曲線の非単調性（$`p`$ = 0.04，0.08 で高い）は，スイープ曲線全体の平行移動として現れており，BER = 0 のクリーン画質も同時に高い．Train BER の値そのものによる効果よりも，run ごとの学習の進み方の違いによる可能性が高い．Train BER が異なる run は反転マスク系列が異なり，学習率の減衰時期も 25〜80 エポックと大きく異なる．減衰時期と画質の相関が強いこと（5.5 節）から，ReduceLROnPlateau の減衰時期が run 間のばらつきの主要因の一つと考えられる．ただし，これは 30 run の相関であり，因果関係は検証していない．

1 項のモデルは，学習時の BER に応じて最適な Test BER が移動し，Train BER が大きいほどクリーン画質を犠牲にして学習時の通信路に特化する．Train BER ≤ 0.03 ではこの特化は見られず，反転の影響が小さい領域では 1 項損失が 2 項損失より高いクリーン画質と一致 BER の画質を与えた．$`p`$ = 0.01 の 1 項が BER = 0 で CAE を上回ったことは，少量のビット反転が正則化として働いた可能性を示すが，CAE は order_004 で 50 エポック時点で中断・再開した run であり，乱数系列も対応しないため，この差の解釈には注意を要する．

## 7. 制約

- 結果は 100 エポック時点の比較であり，全 run で Validation 損失が改善中であるため，収束後の優劣とは断定できない．
- seed は 3 であり，一致 BER の PSNR 差の多くは seed 間の標準偏差と同程度である．
- Train BER が異なる run 間では反転マスク系列と学習率の減衰時期が異なり，Train BER 方向の比較は 2 手法間の比較よりも乱数の影響を受けやすい．
- CAE 基準線は order_004 の run（50 エポックで中断・再開，学習時の反転なし）であり，BFR-CAE の run と乱数系列は対応しない．
- Train BER = 0.10 の run は order_005 の run であり，学習時のコード状態の記録は `cb85312` と未コミットの変更（内容は `9a18a00` と同一）である．
- 評価は Kodak 24 枚，Test のマスクは mask_seed = 0 の 1 系列である．

## 8. 次の実験候補

- 収束の確認：代表的な Train BER（例：0.01，0.05，0.10）について，2 手法の学習を 100 エポックから延長し，1 項 − 2 項の差と 1 項の特化（PSNR 最大の Test BER の移動）が保たれるかを確認する．
- run 間のばらつきの低減：seed 数の追加，または学習率の減衰時期を固定したスケジュール（エポック固定の段階的減衰など）での比較により，ReduceLROnPlateau の減衰時期の影響を切り分ける．
- 評価のばらつきの見積り：Kodak の反転マスクを複数の mask_seed で評価し，Test マスクによる変動と学習 seed による変動を分ける．
- Train BER ≤ 0.03 で 1 項が CAE と 2 項を上回った現象について，Train BER = 0.005 などより小さい BER と CAE（同一の乱数条件で新規に学習）を含めて確認する．
- 未解決の論点：1 項損失を採用する場合のクリーン画質の低下（$`p`$ = 0.10 で約 1.5 dB）をどう扱うか（通信路の BER が既知である前提の妥当性，Test BER が Train BER と異なる場合の評価基準）．
