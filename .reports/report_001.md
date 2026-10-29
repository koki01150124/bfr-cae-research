# report_001：BFR-CAE 研究基盤の新規実装と初期検証

## 1. 概要

既存研究コード `../autoencoder/` の CAE と BFR-CAE を，Python・PyTorch で新規に実装した．
新規実装は参照実装と同一の重み・入力・反転マスクに対して，順伝播，二元対称通信路（Binary Symmetric Channel，BSC），損失，全パラメータの勾配，1 エポックの学習後のパラメータ，Kodak での評価値（MSE，SSIM，MS-SSIM，$`{\rm MSE}(\hat{X}, \tilde{X})`$，bpp）がビット単位で一致した．
PSNR のみ，対数計算の精度差（float32 と float64）により最大 $`9 \times 10^{-7}`$ dB の差がある．
DIV2K の先頭 128 枚を用いた小規模学習（3 手法，2 seed，40 エポック，20 エポック時点からの再開を含む）では，全 run で損失が低下し，NaN や Inf は発生しなかった．
仕様確認の過程で，README と実際の Notebook の間で BFR-CAE の BER 抽出方式が異なること，BSC の実装で反転経路の勾配が潜在ビットの約半数で 0 になることなど，研究結果に影響しうる挙動を確認した．
これらは修正せずに，参照実装と同じ挙動で実装したうえで本報告に記録する．

- 参照リポジトリ：`/home/user/workspace/autoencoder`
- 参照 SHA：`769153bd6aac2a4124cd93e85f05186cce64075b`（作業ツリーに未コミットの変更なし．読み取りのみで，変更・コミット・Push はしていない）
- 読んだ範囲：`README.md`，`src/*.py`，`notebooks/01_train.ipynb` のコードセル，`notebooks/02_eval.ipynb` のコードセルの一部，`git log`．Notebook の出力と `archive/` は読んでいない．

## 2. 新規構成と採用理由

```text
programs/ex001_div2k_bfr_cae/
    model.py              # CAE，binarize（STE），clip_ste，sample_flip_mask / flip_bits / bsc，bpp_from_shapes，load_model
    data.py               # DIV2K パッチ，Kodak，合成画像，load_dataloader
    train.py              # loss_func，metrics_func，iteration → epoch → train，CLI（探索空間 × seed）
    evaluate.py           # Kodak での BER スイープ評価 CLI
    compare_reference.py  # 参照実装を読み取り専用で import し，数値を比較する
tests/                    # test_model.py，test_train.py，test_data.py（34 件）
visualize_result.ipynb    # outputs/ を走査し，seed 平均 ± 標準偏差を描画する
```

採用理由は以下の通りである．

- 参照実装では手法ごとに学習関数（`train_standard`，`train_bitflip`，`train_twostage`）が重複し，実験条件が Notebook のセルに分散していた．新規実装では手法の差を `METHODS` 辞書の `objective`（`clean` / `average`）と `ber_sampling`（`fixed` / `uniform`）の 2 つの値に集約し，学習ループを 1 つにした．
- 演算の単位（`binarize`，`clip_ste`，`sample_flip_mask`，`flip_bits`，`loss_func`）を関数として分離した．これにより，手計算に基づく単体テストと，反転マスクを固定した参照実装との比較ができる．
- 評価では反転マスクを `(mask_seed, BER)` ごとに固定した乱数生成器で生成する．そのため，同じ BER では全モデル・全 seed に同一のマスク列が与えられ，対応のある比較ができる．参照実装は大域乱数を用いており，評価値は呼び出し順に依存していた．
- 学習の再開に必要な状態（重み，Adam，ReduceLROnPlateau，エポック，torch・CUDA・DataLoader・BER 抽出の各乱数状態）を `last_checkpoint.pth` にまとめて保存した．再開した学習と連続した学習は，CPU と GPU のどちらでも，ログとパラメータがビット単位で一致する．
- ディレクトリ構成，`load_dataloader` / `load_model` / `iteration` / `epoch` / `train` の関数形式，`outputs/{実験}/{手法}/{ハイパーパラメータ}/{seed}/` の保存形式は，プロジェクト共通の実験規約に従った．
- 設定は `train.py` 内の `SEARCH_SPACE` と `DEFAULTS` を既定値とし，CLI 引数または `--config`（JSON）で上書きする．YAML のパーサや設定クラスのような追加の抽象化は導入していない．

## 3. 仕様確認の結果

### 3.1 演算と入出力形状

| 項目 | 参照実装の挙動（新規実装も同一） |
| :---: | :--- |
| Encoder | ReflectionPad(2)＋Conv5x5/2（3→64）→LReLU→同（64→128）→LReLU→残差ブロック×3（ReflectionPad＋Conv3x3×2）→ReflectionPad(2)＋Conv5x5/2（128→C）→GroupNorm(1, C)→Sigmoid |
| 潜在の形状 | 入力 (B, 3, H, W) に対して (B, C, ⌈⌈⌈H/2⌉/2⌉/2⌉, ⌈⌈⌈W/2⌉/2⌉/2⌉) となる．H と W が 8 の倍数のときは (B, C, H/8, W/8) である |
| 二値化 | $`\hat{z} = {\mathbb 1}[z \ge 0.5]`$．逆伝播は恒等（STE） |
| BSC | $`m \sim {\rm Bernoulli}(p)`$，$`\tilde{z} = \lvert \hat{z} - m \rvert`$．$`p \le 0`$ のときは $`\hat{z}`$ をそのまま返す |
| Decoder | Conv3x3（C→512）→PixelShuffle(2)→LReLU→残差ブロック×3（ゼロパディング）→Conv3x3（128→256）→PixelShuffle(2)→LReLU→Conv3x3（64→12）→PixelShuffle(2) |
| 出力 | $`{\rm clip}(\cdot, 0, 1)`$．逆伝播は範囲外でも恒等（STE） |
| bpp | $`C h w / (H W) = C/64`$（C=128 で 2 bpp，C=640 で 10 bpp） |
| パラメータ数 | 3,283,212（C=128） |

### 3.2 目的関数と学習条件

| 項目 | 参照実装の挙動 |
| :---: | :--- |
| CAE の損失 | $`{\rm MSE}(X, \hat{X})`$（全画素の平均） |
| BFR-CAE の損失 | `loss_mode="average"`：$`({\rm MSE}(X, \hat{X}) + {\rm MSE}(X, \tilde{X}))/2`$．$`\hat{z}`$ は両経路で共有され，反転経路の勾配も Encoder に流れる |
| 学習時の BER | `random_ber=True`：バッチごとに `random.uniform(0, TRAIN_BER_MAX)`．`random_ber=False`：常に `TRAIN_BER_MAX` |
| 最適化 | Adam（lr = $`10^{-4}`$），勾配クリップ（全パラメータのノルムを 1.0 に制限），ReduceLROnPlateau（factor 0.3，patience 3） |
| 学習データ | DIV2K 800 枚．1 エポックで各画像からランダムな 128×128 パッチを 1 枚切り出し，左右・上下反転をそれぞれ確率 0.5 で適用する．バッチ 32 のとき 1 エポックは 25 ステップ |
| 検証・評価データ | Kodak 24 枚．画像全体（768×512 または 512×768）をバッチ 1 で入力する |
| 検証時の BER | `TEST_BER = TRAIN_BER_MAX` |
| スケジューラの監視対象 | CAE は Kodak の $`{\rm MSE}(X, \hat{X})`$，BFR-CAE は Kodak の平均損失 |
| 評価に使うモデル | 最終エポック（`epoch050.pth`）．best の選択はしていない |
| 評価指標 | 画像ごとに MSE，PSNR $`= 10 \log_{10}(1/\max({\rm MSE}, 10^{-10}))`$，SSIM・MS-SSIM（pytorch_msssim，data_range=1，win_size=7）を求め，24 枚で平均する．$`{\rm MSE}(\hat{X}, \tilde{X})`$ も同様 |

### 3.3 README とコードの差異，および結果に影響する挙動

1. **BFR-CAE の BER 抽出方式**．README には「BER は各バッチで $`[0, {\rm TRAIN\_BER\_MAX}]`$ から一様サンプリング」と書かれている．一方，`01_train.ipynb` で図中のラベルが「BFR-CAE」になっているモデルは `bitflip_fixed` であり，`train_bitflip(..., random_ber=False)` で呼ばれるため **BER は常に TRAIN_BER_MAX に固定**されている．この区別はコミット `18655fb` で導入されたもので，それ以前の `train_bitflip` は常に一様抽出だった．どちらが論文上の BFR-CAE であるかは，コードからは判断できない．新規実装では `bfr_cae_fixed` と `bfr_cae_uniform` の両方を実装した．
2. **現在の Notebook の損失モード**．`01_train.ipynb` の現在値は `BITFLIP_LOSS_MODE = "flip_only"`（ex012 の ablation）である．平均損失の BFR-CAE を学習していたのは，それより前の実験である．Flip-only は今回の対象外のため実装していない．
3. **BSC の勾配**．`torch.abs(z_hat - m)` の勾配は $`{\rm sign}(\hat{z} - m)`$ である．このため，反転経路から Encoder への勾配は，$`(\hat{z}, m) = (0, 0)`$ と $`(1, 1)`$ では 0，$`(1, 0)`$ では $`+1`$，$`(0, 1)`$ では $`-1`$ となる．学習済みの `bfr_cae_fixed`（seed 0）では Kodak 上で $`P(\hat{z}=0) = 0.545`$ だった．$`p = 0.1`$ の場合，**約 53.6% のビットで反転経路の勾配が 0 になり，約 5.4% で勾配の符号が反転する**（`outputs/ex001_div2k_bfr_cae/reference_comparison/bsc_grad_stats.json`）．クリーン経路の勾配は全ビットに流れる．XOR の微分として意図した挙動かどうかは不明である．
4. **テスト集合による学習制御**．スケジューラは Kodak（最終評価に使う集合）の損失を監視している．このため，学習率の減衰がテスト集合に依存する．
5. **検証損失の確率性**．参照実装の検証では，反転マスクを大域乱数から毎回生成している．そのため，検証損失とスケジューラの挙動はマスクの抽出に依存する．
6. **CAE の `train_tilde`**．参照実装は，パラメータ更新の後にもう一度順伝播して反転経路の MSE を記録している．新規実装は更新前の順伝播で記録する．どちらも記録用の値であり，学習には影響しない．
7. **復元図と評価値の入力方法**．参照実装の可視化（`show_*`）は 128×128 のパッチ単位で推論している．一方，評価値（`evaluate_with_bitflip`）は画像全体で推論している．
8. **データのパス**．Notebook の `DIV2K_DIR` と `KODAK_DIR`（`/home/user/workspace/Autoencoder/data/...`）は本環境に存在しない．本作業では `../test01/datasets/ex001_bfr_cae/common/` の DIV2K（800 枚，PNG）と Kodak（24 枚）を使った．枚数と画像サイズは一致したが，参照実験で使ったファイルと同一かどうかはハッシュで確認していない．

## 4. 新規実装での判断（参照実装と異なる点）

参照実装の計算仕様（目的関数，演算，最適化の条件，データ前処理）は変更していない．
以下の点は計算結果の期待値を変えないが，乱数の実現値や管理方法が参照実装と異なる．

| 項目 | 参照実装 | 新規実装 | 影響 |
| :---: | :--- | :--- | :--- |
| 検証時の反転マスク | 大域乱数 | `val_mask_seed` で固定（全エポック・全モデルで同一） | 検証損失とスケジューラの挙動が決定論的になる．マスクの分布は同一 |
| 評価時の反転マスク | 大域乱数 | `(mask_seed, BER)` で固定 | モデル間で対応のある比較ができる |
| 一様抽出の BER | Python の `random` | `numpy.random.default_rng(seed)` | 分布は同一 |
| best モデル | 保存しない（全エポックを保存） | 検証損失が最小のエポックを `best_model.pth` に保存 | 検証集合が Kodak の場合，テスト集合の情報が漏れる．再現実験では `last` を使う |
| 検証集合 | Kodak のみ | `--val-source kodak`（既定，参照実装と同じ）または `div2k_split`（9:1 分割） | 既定値は参照実装と同じ |
| 保存 | 毎エポックの state_dict | `last_checkpoint.pth`（再開用）と `best_model.pth` | 毎エポックの重みは保存しない |

## 5. 単体テストと数値検証

### 5.1 単体テスト

`.venv_pytorch/bin/python -m pytest tests -q` の結果は **34 件すべて通過**（約 6 秒）である．
期待値は定義式から独立に求めた．

| 対象 | 主な確認内容 |
| :---: | :--- |
| 二値化 | しきい値の境界（0.4999→0，0.5→1），逆伝播が恒等であること |
| Clip | 範囲外を [0,1] にクランプすること，範囲外でも勾配が 1 であること |
| BSC | $`p=0`$ で入力オブジェクトをそのまま返すこと，$`p=1`$ で全ビットが反転すること．$`p \in \{0.01, 0.1, 0.5\}`$ で反転率が二項分布の 5σ 以内に入り，出力が XOR と一致すること．勾配の符号表，乱数生成器による再現性，範囲外の $`p`$ で例外になること |
| 形状と bpp | 128×128，512×768，64×96 で潜在の形状が (B, C, H/8, W/8) になり，値が {0,1} であること．bpp = C/64（128→2，640→10） |
| 損失と指標 | $`x=0`$，$`\hat{x}=0.1`$，$`\tilde{x}=0.3`$ で clean = 0.01，average = 0.05 になること．PSNR が 20 / 40 / 100 dB になること．PSNR が画像ごとの値の平均であること |
| 勾配の経路 | BER=0 で平均損失がクリーン損失と一致すること．CAE の Encoder 勾配がクリーン損失だけの勾配と一致すること．BFR-CAE では反転経路の勾配が Encoder に届くこと．NaN を含む入力で例外になること |
| BER の抽出 | fixed は常に最大値，uniform は $`[0, p_{\max})`$ で平均が $`p_{\max}/2`$，検証時は最大値 |
| 保存と復元 | 2 エポック学習した後に再開して 3 エポック目まで進めた結果が，連続した 3 エポックの学習とログ・パラメータ・Adam の step 数で一致すること（CPU と GPU）．学習済みの条件をスキップすること．保存した重みから同一の出力が得られること |
| 評価 | $`p=0`$ で $`{\rm MSE}(\hat{X}, \tilde{X}) = 0`$，同じ `mask_seed` で同じ結果が得られること，bpp |
| データ | DIV2K のパッチの形状と値域，Kodak の 24 枚の画像サイズ，`div2k_split` が 720:80 に分割され重複がないこと，合成画像の決定性 |

### 5.2 参照実装との数値比較

`compare_reference.py` の結果を以下に示す（RTX 3090，torch 2.13.0+cu130，決定論モード，`outputs/ex001_div2k_bfr_cae/reference_comparison/result.json`）．
参照実装のパラメータを定義順に新規実装へコピーし，反転マスクは同じ大域乱数シードから生成して比較した．

| 比較項目 | 入力 | 最大絶対誤差 |
| :---: | :---: | :---: |
| 同一 seed（0）での初期パラメータ | — | 0 |
| $`z`$，$`\hat{z}`$，$`\hat{x}`$ | Kodak の 128×128 パッチ×2，Kodak 全体画像×1 | 0 |
| BSC（$`p = 0, 0.05, 1`$） | 同上 | 0（反転率は 0，0.050〜0.052，1） |
| CAE の損失と全パラメータの勾配 | 同上 | 0 |
| BFR-CAE（average，$`p=0.05`$）の損失と全パラメータの勾配 | 同上 | 0 |
| `train_standard` と新規 `epoch`（1 エポック後のパラメータ） | 合成画像 16 枚，C=32 | 0（学習による変化量は最大 0.0040） |
| `train_bitflip(random_ber=False)` と新規 `epoch` | 同上，$`p=0.1`$ | 0 |
| MSE，SSIM，MS-SSIM，$`{\rm MSE}(\hat{X}, \tilde{X})`$，bpp | Kodak 4 枚，$`p \in \{0, 0.05, 0.1\}`$ | 0 |
| PSNR，$`{\rm PSNR}(\hat{X}, \tilde{X})`$ | 同上 | $`\le 9 \times 10^{-7}`$ dB |

評価値の比較には，同一 seed で初期化した未学習の重み（C=128）を使った．評価の計算過程の一致を確認するためであり，評価値そのものに意味はない．
許容誤差は PSNR のみ $`10^{-6}`$ dB とし，それ以外は完全一致を基準とした．
PSNR の差は，参照実装が `float(mse)` を用いて float64 で $`\log_{10}`$ を計算し，新規実装が float32 のテンソルで計算することによる．
比較していない項目は，一様抽出の BER の実現値（乱数源が異なる），DataLoader のワーカーを使ったデータ拡張の乱数，複数エポックにわたるスケジューラの挙動（検証マスクの乱数源が異なる），および参照実装の学習済み重みである．参照の学習済み重みは本環境に存在しない．

## 6. 小規模学習

### 6.1 条件

| 項目 | 値 |
| :---: | :--- |
| 手法 | `cae`，`bfr_cae_fixed`，`bfr_cae_uniform` |
| 学習データ | DIV2K の先頭 128 枚（名前順）．1 エポックあたり 128 パッチ，8 ステップ |
| 検証・評価データ | Kodak 24 枚（画像全体） |
| C / bpp | 128 / 2 |
| $`p_{\max}`$（学習と検証の BER） | 0.1 |
| バッチ，学習率，エポック数 | 16，$`10^{-4}`$，40（20 エポック学習した後，CLI から再開して 40 エポックまで学習） |
| seed | 0，1 |
| 設定ファイル | `outputs/ex001_div2k_bfr_cae/smoke_config.json` |
| 計算資源 | RTX 3090，1 run あたり約 1.5 秒/エポック，DRAM 約 1.9 GB，VRAM 1 GB 未満．6 run を逐次実行した |

40 エポックで 320 ステップであり，参照実験（50 エポック × 25 ステップ = 1250 ステップ，800 枚）より大幅に小規模である．
**以下の数値は動作確認のためのものであり，既存研究の性能の再現を示すものではない．**

### 6.2 学習の挙動

![loss](../outputs/ex001_div2k_bfr_cae/figures/curve_loss.png)

上図は学習損失（破線）と検証損失（実線）の推移であり，横軸はエポック（0 は学習前），縦軸は各手法の目的関数の値（対数軸），塗りつぶしは 2 seed の ±1 標準偏差である．
CAE の損失はクリーン MSE，BFR-CAE の損失は平均損失であり，定義が異なるため手法間で縦軸の値を直接比較することはできない．
全 6 run で，学習損失は約 0.22 から 0.0073〜0.0094 へ，検証損失は約 0.194 から 0.0068〜0.0084 へ低下した．
ログの全数値に NaN や Inf はなかった．
20 エポック目からの再開（全 6 run で `[resume] epoch 20 から再開` を確認）の前後で，曲線に不連続は見られない．
ReduceLROnPlateau による学習率の減衰（$`10^{-4} \to 3 \times 10^{-5}`$）は，cae の seed 0 を除く 5 run で発生した．

![grad](../outputs/ex001_div2k_bfr_cae/figures/curve_grad_norm.png)

上図はクリップ前の勾配ノルムのエポック平均であり，左が Encoder，右が Decoder である．
全手法で Encoder と Decoder の両方に 0 でない勾配が流れており，二値化の STE を通って Encoder まで勾配が伝わっていることを確認した．
BFR-CAE の反転経路は，`train` 時に勾配付きで計算している（単体テストで確認済み）．

### 6.3 Kodak での BER スイープ評価

最終エポックの重み（`eval_kodak_last.json`，`evaluate.py`）で，BER を 0 から 0.1 まで 0.01 刻みで変えて評価した．

![psnr](../outputs/ex001_div2k_bfr_cae/figures/ber_psnr_last.png)
![shift](../outputs/ex001_div2k_bfr_cae/figures/ber_mse_hat_tilde_last.png)

上の 2 図の横軸は BER，縦軸はそれぞれ $`{\rm PSNR}(X, \tilde{X})`$ と $`{\rm MSE}(\hat{X}, \tilde{X})`$ であり，エラーバーは 2 seed の標準偏差である．

| 手法 | BER | PSNR [dB] | SSIM | MS-SSIM | $`{\rm MSE}(\hat{X}, \tilde{X})`$ |
| :---: | :---: | :---: | :---: | :---: | :---: |
| cae | 0 | 21.93 ± 0.14 | 0.461 ± 0.010 | 0.787 ± 0.008 | 0 |
| cae | 0.05 | 21.67 ± 0.05 | 0.416 ± 0.009 | 0.747 ± 0.008 | 0.00092 ± 0.00002 |
| cae | 0.1 | 20.98 ± 0.18 | 0.381 ± 0.008 | 0.710 ± 0.007 | 0.00267 ± 0.00007 |
| bfr_cae_fixed | 0 | 21.49 ± 0.07 | 0.445 ± 0.009 | 0.756 ± 0.002 | 0 |
| bfr_cae_fixed | 0.05 | 21.26 ± 0.07 | 0.412 ± 0.009 | 0.725 ± 0.002 | 0.00052 ± 0.00001 |
| bfr_cae_fixed | 0.1 | 20.99 ± 0.06 | 0.382 ± 0.008 | 0.695 ± 0.003 | 0.00119 ± 0.00006 |
| bfr_cae_uniform | 0 | 21.55 ± 0.20 | 0.446 ± 0.006 | 0.758 ± 0.003 | 0 |
| bfr_cae_uniform | 0.05 | 21.33 ± 0.19 | 0.407 ± 0.003 | 0.723 ± 0.003 | 0.00061 ± 0.00001 |
| bfr_cae_uniform | 0.1 | 20.98 ± 0.19 | 0.372 ± 0.001 | 0.688 ± 0.003 | 0.00149 ± 0.00001 |

全条件で bpp は 2.0 だった．
BER = 0 では，CAE の PSNR が BFR-CAE の 2 方式より約 0.4 dB 高い．
これに対して $`{\rm MSE}(\hat{X}, \tilde{X})`$ は，BER = 0.1 で CAE が 0.00267，`bfr_cae_fixed` が 0.00119，`bfr_cae_uniform` が 0.00149 であった．BFR-CAE は，ビット反転による復元画像の変化を小さくする方向に学習されていた．
BER = 0.1 の PSNR は 3 手法ともほぼ同じ値（20.98〜20.99 dB）であり，この学習規模では反転耐性による PSNR の改善は見られなかった．
best の重み（`eval_kodak_best.json`）でも同様の傾向だった．ただし，best は Kodak の検証損失で選んでいるため，テスト集合の情報が漏れており，性能比較には使えない．
2 seed で 320 ステップという条件のため，手法間の差の有意性や，既存研究の数値との一致は評価していない．

## 7. 完了条件の確認

| 完了条件 | 状況 |
| :---: | :--- |
| CAE と BFR-CAE の学習と評価を CLI から実行できる | `train.py`（探索空間 × seed，スキップと再開に対応），`evaluate.py`（BER スイープ）で実行した |
| 主要演算の単体テストが通過し，既存実装との差異が説明されている | 34 件が通過した．参照実装とビット単位で一致し，PSNR の差 $`\le 9 \times 10^{-7}`$ dB の理由も説明した（5.2 節） |
| 小規模学習とチェックポイントからの評価が成功する | 6 run の学習，20→40 エポックの再開，last と best の評価が成功した |
| 未検証事項と残作業が明確である | 8 節に記載した |

## 8. 未解決の論点と次の作業の候補

### 8.1 研究者の判断が必要な事項

1. **BFR-CAE の BER 抽出方式の確定**（3.3 節の 1）．論文や過去の結果で「BFR-CAE」とされているモデルが `bitflip_fixed`（BER 固定）か一様抽出かを確定する必要がある．ex005〜ex011 の各実験で使われた方式は，参照実装の `config.json` に `random_ber` が記録されていないため，コードからは判断できない．
2. **BSC の勾配の扱い**（3.3 節の 3）．現在の挙動を維持するか，変更するかを判断する必要がある．変更案は，$`\tilde{z} = \hat{z} + m - 2 \hat{z} m`$（勾配 $`1 - 2m`$，反転したビットでは符号を反転して全ビットに伝える）や，$`\tilde{z} = \hat{z} + {\rm sg}(\tilde{z} - \hat{z})`$（全ビットで恒等の STE）である．これは研究結果に影響する変更のため，独断で実装していない．
3. **検証集合の分離**（3.3 節の 4）．スケジューラと best の選択に Kodak を使い続けるかを判断する必要がある．代替として，`--val-source div2k_split` を実装済みである．公式の DIV2K validation（100 枚）は本環境にない．

### 8.2 本格的な再現実験に向けた残作業

- 参照実装の学習済みチェックポイント（例：ex007 の `epoch050.pth`）が手に入れば，新規 `evaluate.py` で評価して，参照実装の評価値と照合する．
- 参照実験と同じ条件（DIV2K 800 枚，バッチ 32，50 エポック，C ∈ {128, 640}，$`p_{\max} \in \{0.01, …, 0.1\}`$，複数 seed）で学習し，Kodak での性能を参照結果と比較する．このとき，現在の環境で 1 run あたりのデータ読み込み時間を測定し，並列数を決める．
- 参照実験で使った DIV2K と Kodak のファイルの同一性を，ハッシュで確認する．
- 復元画像の可視化（BER ごとの復元例）は未実装である．参照実装と比較する場合は，パッチ単位の推論か画像全体の推論かを明示する必要がある．
- Two-stage と Flip-only は今回の対象外であり，未実装である．
- `tokens.json` が存在しないため，`.ai/ai-agent/`（Gemini API を使用）による次の Order の自動生成は，まだ実行できない．仮想環境 `.ai/ai-agent/.venv_agent` は構築済みである．
