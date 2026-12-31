# bfr-cae-research

通信路のビット反転に強い，固定長の画像圧縮オートエンコーダの研究用リポジトリである．

JPEG やエントロピー符号化を用いる圧縮は，同じビットレートでの画質が高い一方，わずかなビット反転で画像全体が壊れることがある．
本研究では，全ての画像を同じビット数で表す固定長の方式を用いて，ビット反転への強さと画質の両立を目指す．

![ビット誤り率と PSNR の関係](outputs/ex006_kodak_bsc_2bpp/figures/fig_ber_psnr.png)

図1：約 2 bpp でのビット誤り率（Bit Error Rate，BER）と PSNR の関係（Kodak24）．可変長の CAE と JPEG は BER $`10^{-5}`$ で大きく劣化し，固定長の 3 手法はほとんど劣化しない．この図の二値 CAE と BFR-CAE は，学習量が VP-CAE より大幅に少ない（[主な結果](#主な結果)の注意を参照）．

## 扱う手法

| 手法 | 符号 | 概要 |
|---|---|---|
| 二値 CAE | 固定長 | Encoder の出力を 0 と 1 に二値化して送る．比較の基準である |
| BFR-CAE（Bit-Flip Robust CAE） | 固定長 | 二値 CAE の学習時にビット反転を加え，反転に強くする |
| VP-CAE | 固定長 | 特徴量 $`{\mathbf z}`$ をベクトルパターン $`{\mathbf V}`$ の和 $`{\mathbf V}{\mathbf a}`$ で近似し，二値の係数 $`{\mathbf a}`$ を送る．初期の文書では BP-AE と呼ぶ |
| CAE | 可変長 | [Theis et al., 2017](https://arxiv.org/abs/1703.00395) の再現実装．エントロピー符号化を用いる |
| JPEG，JPEG 2000 | 可変長 | 従来の符号化方式 |

ビットレートは 1 画素あたりのビット数（bits per pixel，bpp）で表す．固定長の 3 手法は，8×8 画素ごとに $`C`$ ビットを送るため $`C/64`$ bpp となる．

## 主な結果

評価画像は全て Kodak24 である．

**ビット反転への強さ（約 2 bpp，PSNR [dB]，[report_021](.reports/report_021.md)）**

| BER | VP-CAE | 二値 CAE | BFR-CAE | CAE | JPEG |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 0 | 28.82 | 25.41 | 24.57 | 39.70 | 36.87 |
| $`10^{-5}`$ | 28.82 | 25.41 | 24.57 | 20.56 | 16.99 |
| 0.01 | 26.84 | 25.31 | 24.52 | 10.99 | 12.79 |
| 0.1 | 20.08 | 23.32 | 23.85 | 11.04 | 12.79 |

- ビット反転への強さは，固定長の 3 手法に共通する性質である．1 ビットの反転の影響は，VP-CAE が二値 CAE の約 8 倍と大きい．
- 注意：この表の二値 CAE と BFR-CAE の学習は約 2,500 更新であり，VP-CAE の Autoencoder（1,000,000 更新）より大幅に少ない．BER 0 の画質の差を，方式の優劣とみなすことはできない．

**学習量と構造をそろえた比較（ビット反転なし，3 seed の平均，[report_022](.reports/report_022.md)，[report_028](.reports/report_028.md)）**

| bpp | 手法 | PSNR [dB] | SSIM | MS-SSIM |
|:---:|---|:---:|:---:|:---:|
| 0.25 | 二値 CAE | **26.44** | **0.762** | **0.920** |
| 0.25 | VP-CAE | 22.50 | 0.453 | 0.697 |
| 0.5 | 二値 CAE | **28.35** | **0.831** | **0.949** |
| 0.5 | VP-CAE | 24.44 | 0.562 | 0.802 |
| 0.75 | 二値 CAE | **29.85** | **0.872** | **0.963** |
| 0.75 | VP-CAE | 25.50 | 0.615 | 0.841 |
| 1 | 二値 CAE | **30.87** | **0.898** | **0.971** |
| 1 | VP-CAE | 26.34 | 0.657 | 0.866 |
| 1.5 | 二値 CAE | **32.11** | **0.921** | **0.977** |
| 1.5 | VP-CAE | 27.74 | 0.715 | 0.899 |
| 2 | 二値 CAE | **33.07** | **0.937** | **0.981** |
| 2 | VP-CAE | 28.81 | 0.756 | 0.918 |

- 学習量をそろえると，二値 CAE が VP-CAE を全ての指標で上回る．
- VP-CAE の Decoder を近似した特徴量で追加学習すると，2 bpp の PSNR は 28.82 dB から 32.51 dB に上がり，二値 CAE との差は約 0.5 dB に縮まった（1 seed の暫定の結果，[report_030](.reports/report_030.md)）．
- 同じ 2 bpp で，CAE は 39.72 dB，JPEG は 37.00 dB であり（[report_016](.reports/report_016.md)），固定長の手法の画質の向上が課題である．

## セットアップ

動作を確認した環境は，Linux（WSL2），Python 3.12，PyTorch 2.13.0（CUDA 13.0），NVIDIA RTX 3090 である．[uv](https://docs.astral.sh/uv/) を用いる．

```bash
git clone --recurse-submodules https://github.com/koki01150124/bfr-cae-research.git
cd bfr-cae-research
uv venv .venv_pytorch --python 3.12
uv pip install --python .venv_pytorch/bin/python -r requirements_pytorch.txt --index-strategy unsafe-best-match
```

データセットはリポジトリに含まれない．[DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/) と [Kodak](https://r0k.us/graphics/kodak/) を取得し，次のように配置する．

```text
datasets/raw/
├── DIV2K_train_HR/   # 0001.png 〜 0800.png（学習）
├── DIV2K_valid_HR/   # 0801.png 〜 0900.png（検証）
└── kodak/            # kodim01.png 〜 kodim24.png（評価）
```

学習済みの重みもリポジトリに含まれないため，評価の前に学習が必要である．
また，Theis 構造を用いる実験（ex003 以降）は，別リポジトリの再現実装 [theis-cae](https://github.com/koki01150124/theis-cae) とその前処理済みデータを必要とする．場所は `programs/ex003_kodak_vpcae_theis/common.py` の `THEIS_ROOT` と，`programs/ex005_div2k_ae_noise/figures.py` の `CURVES` に絶対パスで書かれているため，環境に合わせて変更する．ex001 と ex002 は `theis-cae` なしで実行できる．

## 実行例

二値 CAE と BFR-CAE を学習し，Kodak24 で評価する例を示す．

```bash
# 学習
.venv_pytorch/bin/python programs/ex001_div2k_bfr_cae/train.py --methods cae bfr_cae_fixed --seeds 0 1 2

# 評価（--run-dir に学習結果のディレクトリを指定する）
.venv_pytorch/bin/python programs/ex001_div2k_bfr_cae/evaluate.py --run-dir RUN_DIR --which last

# テスト（一部は theis-cae，データセット，学習済みの重みを必要とする）
.venv_pytorch/bin/python -m pytest tests -q
```

他の実験の実行方法は [document.md](document.md) にまとめている．

## 実験の一覧

| 実験 | 内容 | レポート |
|---|---|---|
| ex001 | 二値 CAE と BFR-CAE の比較，BFR-CAE の改良 | [001](.reports/report_001.md)〜[012](.reports/report_012.md) |
| ex002 | VP-CAE の実現性の検証 | [013](.reports/report_013.md) |
| ex003 | Theis 構造の VP-CAE の評価，学習していない種類の画像での評価 | [016](.reports/report_016.md)，[017](.reports/report_017.md) |
| ex0031 | パターン数を大きく増やした VP-CAE | [018](.reports/report_018.md) |
| ex004 | VP-CAE の End-to-End 学習 | [019](.reports/report_019.md) |
| ex0032，ex005 | 特徴量の表し方の変更と，ノイズを加えた Autoencoder による改善 | [020](.reports/report_020.md) |
| ex006 | 5 手法のビット反転への強さの比較 | [021](.reports/report_021.md) |
| ex007 | 学習量と構造をそろえた二値 CAE と VP-CAE の比較 | [022](.reports/report_022.md)，[028](.reports/report_028.md) |
| ex008 | VP-CAE の Decoder の追加学習（2 bpp，1 seed） | [030](.reports/report_030.md) |

ex0011〜ex0017 は ex001 の条件を変えた実験であり，プログラムは `programs/ex001_div2k_bfr_cae/` を共用する．

## ディレクトリ構成

```text
./
├── programs/     # 実験ごとのプログラム
├── outputs/      # 実験結果（数値，図，ログ．重みと復元画像は Git 管理外）
├── tests/        # pytest によるテスト
├── slides/       # 発表スライド
├── .orders/      # 実験の計画と作業の指示
├── .reports/     # 実験のレポート
├── .ai/          # AI エージェント用の規約とツール（サブモジュール）
├── document.md   # 計算仕様，全プログラムの役割と実行方法
└── visualize_result.ipynb   # 実験結果の可視化
```

## 参考文献

- L. Theis, W. Shi, A. Cunningham, F. Huszár, "Lossy Image Compression with Compressive Autoencoders," ICLR, 2017. [arXiv:1703.00395](https://arxiv.org/abs/1703.00395)
- E. Agustsson, R. Timofte, "NTIRE 2017 Challenge on Single Image Super-Resolution: Dataset and Study," CVPR Workshops, 2017.（DIV2K）
