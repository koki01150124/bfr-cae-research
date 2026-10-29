# report_003：固定 BER での CAE・BFR-CAE 本格比較実験

## 1. 概要

DIV2K 公式 Train（800 枚）で学習し，DIV2K 公式 Validation（100 枚）を学習制御に，Kodak（24 枚）を学習後の評価だけに用いる評価プロトコル（`div2k_official_val`）で，CAE と BFR-CAE（学習時 BER 0.1 固定）を同じ条件で学習した．
seed 0，1，2 の計 6 run がすべて 50 エポックまで完了し，NaN と Inf は発生しなかった．
Kodak の BER スイープ評価（BER 0〜0.1，0.01 刻み）は，主結果の last と補助結果の best の両方で完了した．

last モデルの 3 seed 平均では，BER = 0 の PSNR は CAE が 24.38 ± 0.35 dB，BFR-CAE が 23.87 ± 0.08 dB であり，BFR-CAE が 0.51 dB 低い．
一方，BER = 0.1 での PSNR の低下量 ΔPSNR は，CAE の 1.94 ± 0.17 dB に対して BFR-CAE は 0.65 ± 0.04 dB であり，BFR-CAE の方が約 1/3 と小さい．
$`{\rm MSE}(\hat{X}, \tilde{X})`$ も，BER = 0.1 で CAE の 0.00198 に対して BFR-CAE は 0.00085 だった．
この 2 指標については，全ての BER > 0 と 3 seed の全てで BFR-CAE の値の方が小さかった．
PSNR の平均値は BER ≈ 0.05 で両手法がほぼ等しくなり，それより大きい BER では BFR-CAE の方が高い．
SSIM と MS-SSIM の平均値は，BER = 0.1 まで全ての BER で CAE の方が高い，またはほぼ同じであった．

本プロトコルは既存研究（Validation = Kodak）とデータの役割が異なるため，旧実験の数値との差を手法改善の効果とはみなさない（7 節）．

## 2. 実験条件

| 項目 | 値 |
| :---: | :--- |
| 手法 | `cae`（通信路なし，$`{\rm MSE}(X, \hat{X})`$），`bfr_cae_fixed`（$`({\rm MSE}(X, \hat{X}) + {\rm MSE}(X, \tilde{X}))/2`$，学習時 BER は 0.1 に固定し，反転マスクはバッチごとに大域乱数から新たに抽出） |
| Train / Validation / Test | DIV2K 公式 Train HR 800 枚 / DIV2K 公式 Validation HR 100 枚 / Kodak 24 枚（学習後の評価のみ） |
| 前処理 | Train：各画像から 1 エポックに 1 枚，128×128 のランダムな切り出しと，左右・上下反転（確率 0.5）．Validation：中央を 8 の倍数に切り出した全体画像．Test：全体画像 |
| モデル | 潜在チャネル数 C = 128（bpp = 2.0），パラメータ数 3,283,212，両手法で同一 |
| 最適化 | Adam（初期 lr = $`10^{-4}`$），勾配クリップ 1.0，ReduceLROnPlateau（factor 0.3，patience 3，監視は Validation 損失），バッチ 32，50 エポック（1 エポック 25 ステップ） |
| Validation の BER | 0.1．反転マスクは `val_mask_seed = 1234` で各エポックの開始時に初期化した乱数生成器から生成し，全エポック・全 run で同一．CAE の Validation 損失は $`{\rm MSE}(X, \hat{X})`$，BFR-CAE は平均損失 |
| Test の BER | 0.00〜0.10（0.01 刻み）．反転マスクは `mask_seed = 0` で BER ごとに固定し，両手法・全 seed で同一のマスク列を用いる |
| seed | 0，1，2 |
| チェックポイント | 主結果は last（50 エポック目），補助結果は best（Validation 損失が最小のエポック） |
| コード | 学習・評価のコミット `5d3534b7c3d4f3b9d8817e659c172c88371e52a1`（全 run の `config.json` に記録．`programs/` と `tests/` に未コミットの変更なし） |
| 設定ファイル | `outputs/ex0011_div2k_bfr_cae_div2kval/order003_config.json` |
| 環境 | RTX 3090，torch 2.13.0+cu130，DataLoader の num_workers = 8（全 run 共通） |

指標は画像ごとに計算して 24 枚で平均した．
$`X`$ は原画像，$`\hat{X}`$ は BER = 0 の復元，$`\tilde{X}`$ は BER = $`p`$ の反転後の復元であり，$`\Delta{\rm PSNR}(p) = {\rm PSNR}(X, \hat{X}) - {\rm PSNR}(X, \tilde{X})`$ とする．
SSIM と MS-SSIM は pytorch_msssim（data_range = 1，win_size = 7）で計算した．
標準偏差は 3 seed の母標準偏差（ddof = 0）である．

## 3. 実施内容と完了 run 一覧

1. 開始時の HEAD は `aee3d06`（ユーザーによるコミット）であり，未追跡のファイルは `order_003.md` のみだった．学習・評価の計算仕様には触れずに，次の 4 点を追加して `5d3534b` としてコミットした．
   - 実行時のコミットと未コミット変更を `config.json` と評価 JSON に記録する機能
   - `train.py` の `--parallel`
   - 代表画像の比較図を作る `show_reconstructions.py`
   - 可視化 Notebook での seed 集計と CSV 出力

   学習後，比較図の行間だけを調整した（計算内容は変更なし）．
2. 設定を確認した（Train 800 枚，Validation 100 枚，bpp 2.0，両手法の `objective` と `ber_sampling`，Validation の参照先は `datasets/raw/DIV2K_valid_HR`）．あわせて，`train.py` が Kodak の関数とパスを import していないことと，order_002 の Kodak 非依存テストが通過することを再確認した．
3. 事前計測（BFR-CAE seed 0，2 エポック，並列数 1）では，1 エポックあたり約 14.5 秒，DRAM 約 1.9 GB，VRAM 約 3.8 GB，GPU 使用率は平均 56% だった．
4. seed 0 の 2 手法を並列数 2 で学習し，学習と Kodak 評価に異常がないことを確認した．その後，seed 1 と 2 の 4 run を並列数 4 で学習した．

| 手法 | seed | エポック | best epoch | 最終 Train 損失 | 最終 Validation 損失 | 学習率の減衰 | 学習時間 | NaN/Inf |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| cae | 0 | 50 | 50 | 0.00391 | 0.00355 | なし | 26.6 分（並列 2） | なし |
| cae | 1 | 50 | 50 | 0.00446 | 0.00397 | 1 回（エポック 37，$`3 \times 10^{-5}`$） | 42.8 分（並列 4） | なし |
| cae | 2 | 50 | 47 | 0.00467 | 0.00415 | なし | 42.8 分（並列 4） | なし |
| bfr_cae_fixed | 0 | 50 | 50 | 0.00554 | 0.00478 | なし | 26.6 分（並列 2） | なし |
| bfr_cae_fixed | 1 | 50 | 48 | 0.00556 | 0.00509 | 1 回（エポック 36，$`3 \times 10^{-5}`$） | 42.6 分（並列 4） | なし |
| bfr_cae_fixed | 2 | 50 | 49 | 0.00577 | 0.00475 | なし | 42.8 分（並列 4） | なし |

学習時間は，並列実行中の各 run の実測時間（`log.json` の `time_sec` の合計）である．
CAE と BFR-CAE では損失の定義が異なるため，損失の値を手法間で直接比較することはできない．
本 Order では途中再開は発生していない．同じ設定で `train.py` を再実行すると，6 run すべてが `[skip]` となり，再学習も上書きもされないことを確認した．

## 4. 検証結果

- **Validation の再現性**：全 6 run の last と best について，チェックポイントから Validation を計算し直した値（loss，$`{\rm MSE}(X, \hat{X})`$，$`{\rm MSE}(X, \tilde{X})`$，$`{\rm MSE}(\hat{X}, \tilde{X})`$）は，学習時のログと完全に一致した（最大絶対誤差 0，`figures/order003_bs32/validation_reproducibility.json`）．
- **Kodak を学習制御に使っていないこと**：学習ログの Validation 値と Scheduler に渡された値は DIV2K Validation に基づく．`train.py` は Kodak を読み込まない．Kodak は学習完了後の `evaluate.py` と `show_reconstructions.py` でのみ使った．代表画像の選定にも Kodak の評価値を使っているが，これは図示する画像を選ぶためだけであり，モデルやハイパーパラメータの選択には使っていない．
- **評価の健全性**：評価 JSON 12 件（6 run × last/best）の全ての値は有限であり，全件が `mask_seed = 0` と評価時のコミット `5d3534b` を記録している．seed 1 と 2 の評価 JSON には，`show_reconstructions.py`（図の行間の調整のみ）が未コミットの変更として記録されている．
- **テスト**：`pytest` の 47 件はすべて通過した．

## 5. 結果

### 5.1 学習曲線

![loss](../outputs/ex0011_div2k_bfr_cae_div2kval/figures/order003_bs32/curve_loss.png)

上図の横軸はエポック（0 は学習前），縦軸は各手法の目的関数（対数軸）である．破線は Train，実線は Validation であり，塗りつぶしは 3 seed の ±1 標準偏差を示す．
両手法とも，Validation 損失は 50 エポックまで緩やかに下がり続けている．6 run 中 4 run で best が最終エポックかその 1〜2 エポック前であり，学習は収束しきっていない．

![lr](../outputs/ex0011_div2k_bfr_cae_div2kval/figures/order003_bs32/curve_lr_grad_norm.png)

上図の左は各 run の学習率，中央と右はクリップ前の Encoder と Decoder の勾配ノルムのエポック平均（3 seed 平均 ± 標準偏差）である．
学習率の減衰は seed 1 の 2 run だけで発生した．勾配は両手法とも Encoder と Decoder の両方に流れていた．

### 5.2 Kodak の BER スイープ（主結果：last，n = 3）

![sweep](../outputs/ex0011_div2k_bfr_cae_div2kval/figures/order003_bs32/kodak_ber_sweep_last.png)

上図の横軸は Test の BER，縦軸は各指標である．点は 3 seed 平均，エラーバーは標準偏差を示す．
全 BER の数値は `figures/order003_bs32/kodak_ber_sweep_last.csv` に，seed ごとの値とともに保存した．

| BER | 手法 | $`{\rm MSE}(X, \tilde{X})`$ | $`{\rm PSNR}(X, \tilde{X})`$ [dB] | SSIM | MS-SSIM | $`{\rm MSE}(\hat{X}, \tilde{X})`$ | ΔPSNR [dB] |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | cae | 0.00413 ± 0.00028 | 24.38 ± 0.35 | 0.613 ± 0.012 | 0.881 ± 0.006 | 0 | 0 |
| 0 | bfr_cae_fixed | 0.00462 ± 0.00009 | 23.87 ± 0.08 | 0.583 ± 0.008 | 0.862 ± 0.004 | 0 | 0 |
| 0.01 | cae | 0.00423 ± 0.00032 | 24.26 ± 0.40 | 0.604 ± 0.012 | 0.874 ± 0.006 | 0.000087 ± 0.000002 | 0.12 ± 0.05 |
| 0.01 | bfr_cae_fixed | 0.00466 ± 0.00010 | 23.82 ± 0.08 | 0.578 ± 0.008 | 0.857 ± 0.005 | 0.000068 ± 0.000003 | 0.05 ± 0.00 |
| 0.03 | cae | 0.00450 ± 0.00042 | 23.95 ± 0.47 | 0.588 ± 0.012 | 0.859 ± 0.006 | 0.00033 ± 0.00001 | 0.43 ± 0.12 |
| 0.03 | bfr_cae_fixed | 0.00477 ± 0.00011 | 23.71 ± 0.09 | 0.568 ± 0.008 | 0.846 ± 0.005 | 0.00021 ± 0.00001 | 0.16 ± 0.01 |
| 0.05 | cae | 0.00487 ± 0.00051 | 23.58 ± 0.51 | 0.572 ± 0.013 | 0.844 ± 0.007 | 0.00067 ± 0.00002 | 0.80 ± 0.16 |
| 0.05 | bfr_cae_fixed | 0.00489 ± 0.00012 | 23.58 ± 0.10 | 0.558 ± 0.008 | 0.835 ± 0.006 | 0.00037 ± 0.00002 | 0.29 ± 0.02 |
| 0.07 | cae | 0.00534 ± 0.00060 | 23.15 ± 0.52 | 0.556 ± 0.013 | 0.829 ± 0.007 | 0.00111 ± 0.00004 | 1.23 ± 0.18 |
| 0.07 | bfr_cae_fixed | 0.00502 ± 0.00013 | 23.45 ± 0.10 | 0.547 ± 0.008 | 0.823 ± 0.006 | 0.00055 ± 0.00003 | 0.42 ± 0.03 |
| 0.1 | cae | 0.00625 ± 0.00071 | 22.44 ± 0.51 | 0.533 ± 0.013 | 0.805 ± 0.007 | 0.00198 ± 0.00008 | 1.94 ± 0.17 |
| 0.1 | bfr_cae_fixed | 0.00526 ± 0.00014 | 23.22 ± 0.11 | 0.529 ± 0.008 | 0.804 ± 0.007 | 0.00085 ± 0.00004 | 0.65 ± 0.04 |

seed ごとの対応のある差（BFR-CAE − CAE，last）は以下の通りである．

| 指標 | seed 0 | seed 1 | seed 2 |
| :---: | :---: | :---: | :---: |
| PSNR，BER = 0 [dB] | −0.85 | −0.63 | −0.04 |
| PSNR，BER = 0.1 [dB] | +0.34 | +0.53 | +1.46 |
| ΔPSNR，BER = 0.1 [dB] | −1.19 | −1.16 | −1.50 |
| $`{\rm MSE}(\hat{X}, \tilde{X})`$，BER = 0.1 | −0.0013 | −0.0011 | −0.0010 |
| SSIM，BER = 0.1 | −0.013 | +0.002 | +0.000 |
| MS-SSIM，BER = 0.1 | −0.004 | −0.003 | +0.004 |

### 5.3 補助結果：best（n = 3）

best の結果は `figures/order003_bs32/kodak_ber_sweep_best.png` と `kodak_ber_sweep_best.csv` に，last とは分けて保存した．
best のエポックは，CAE が 50，50，47，BFR-CAE が 50，48，49 である．
BER = 0 の PSNR は CAE が 24.57 ± 0.17 dB，BFR-CAE が 23.90 ± 0.04 dB，BER = 0.1 の PSNR は CAE が 22.78 ± 0.19 dB，BFR-CAE が 23.24 ± 0.08 dB，ΔPSNR(0.1) は CAE が 1.79 ± 0.05 dB，BFR-CAE が 0.66 ± 0.04 dB だった．
last と同じ傾向であるが，CAE の seed 間のばらつきは last より小さい．

### 5.4 代表画像

![recon](../outputs/ex0011_div2k_bfr_cae_div2kval/figures/order003_bs32/reconstructions/reconstructions.png)

上図は，seed 0 の last モデルについて，入力画像，BER = 0 の復元，BER = 0.1 の復元を手法ごとに並べたものである．
BER = 0.1 の復元は，評価時と同一の反転マスクで生成した（8 枚とも PSNR が評価 JSON の値と一致することを確認した）．
**選定基準**：画像ごとの ΔPSNR(0.1) を両手法で平均し，その中央値に最も近い画像（典型例：kodim06）と最大の画像（最悪例：kodim20）を選んだ（`reconstructions/selection.json`）．
個別の復元画像は `reconstructions/` に PNG（可逆）で保存した．
kodim20 では，CAE の BER = 0.1 の復元で空の領域全体に色の斑点状のノイズが現れた（PSNR 25.83 → 20.14 dB）．BFR-CAE では斑点は少ないが，BER = 0 でも CAE より平坦でぼやけた復元だった（23.76 → 23.32 dB）．

## 6. 考察

- **ビット反転に対する頑健性**：BFR-CAE は，BER > 0 の全範囲で，反転による復元画像の変化 $`{\rm MSE}(\hat{X}, \tilde{X})`$ と PSNR の低下量 ΔPSNR を CAE より小さくした．この差は 3 seed の全てで同じ向きであり，標準偏差に比べて十分大きい．
- **クリーン画質とのトレードオフ**：BFR-CAE は，BER = 0 の画質（PSNR，SSIM，MS-SSIM）が CAE より低い．PSNR の平均値は BER ≈ 0.05 で両手法がほぼ等しくなり，それより大きい BER では BFR-CAE の方が高かった．ただし，SSIM と MS-SSIM では BER = 0.1 でも CAE を上回らず，ほぼ同等にとどまった．BFR-CAE は，反転による画素単位の誤差を抑える一方で，構造的な類似度を改善するには至っていない．
- **CAE の seed 間のばらつき**：CAE の last の PSNR は seed 間の標準偏差が 0.35〜0.52 dB と大きく，特に seed 2 の last は BER = 0 の PSNR が 23.95 dB と低かった．seed 2 の CAE では，最終エポックの Validation 損失（0.00415）が best（エポック 47，0.00382）より悪化しており，last の重みが学習の揺らぎの影響を受けている．BER = 0.1 の PSNR の差（+0.34〜+1.46 dB）のうち，seed 2 の大きな値はこの揺らぎを含む．差の大きさを定量的に述べるには，seed 数の追加や学習の延長が必要である．
- **収束していないこと**：50 エポック（1250 ステップ）の時点でも両手法の Validation 損失は下がり続けており，学習率の減衰も 6 run 中 2 run でしか発生していない．本結果は「この学習予算での比較」であり，収束後の性能差は未確認である．

## 7. 既存研究との違いと限界

- 既存研究（`../autoencoder/` の Notebook）は，Validation（Scheduler の監視）に Kodak を使い，同じ Kodak で最終評価していた．本実験では Validation を DIV2K 公式 Validation に変更し，Kodak を学習制御から切り離した．このため，学習率の減衰のタイミングや last モデルの状態は，既存研究とは異なりうる．**本実験の数値と旧実験の数値の差を，手法改善の効果とはみなさない**．なお，既存研究の学習済み重みと数値結果は本環境に無いため，旧実験との数値比較は実施していない．
- 既存研究の Notebook の Validation（Test）BER は大域乱数による毎回異なるマスクであった．本実験では固定の乱数設定を用いており，Scheduler の挙動は既存研究と一致しない．
- report_001 で記録した BSC の勾配の性質（`|ẑ − m|` により，p = 0.1 では潜在ビットの約 54% で反転経路の勾配が 0 になり，約 5% で符号が反転する）は変更していない．BFR-CAE の結果はこの勾配の性質を含む．
- seed 数は 3 であり，統計的検定は行っていない．
- Kodak のファイルの同一性は，ファイル名と枚数でしか確認していない（report_002 と同じ）．

## 8. 次の検討事項

- **学習予算の拡大**：Validation 損失が下がり続けているため，エポック数を増やして収束後の比較を行う．last と best の差（CAE の seed 2）も小さくなると期待されるが，未確認である．
- **seed 数の追加**：CAE の last のばらつきが大きいため，PSNR の差を定量的に述べるには seed 数を増やす必要がある．
- **学習時 BER の依存性**：学習時の BER（0.1 固定）が，BER = 0 の画質と頑健性のトレードオフをどう変えるかを調べる（例：0.01，0.03，0.05）．
- **BFR-CAE の構造的な画質**：SSIM と MS-SSIM が改善しない理由を，代表画像の誤差の空間分布などから調べる．
- **BSC の勾配方式**：勾配方式を変更する案（report_001 の 8.1 節）を，本プロトコルの基準値と比較して評価する．
- **基準値**：本実験の last の 3 seed 平均（`kodak_ber_sweep_last.csv`）を，今後の改善研究の基準値とする．比較する際は，同じプロトコル，同じ `mask_seed`，同じ学習予算を用いる．
