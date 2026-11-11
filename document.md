# bfr-cae-research

潜在ビット列のビット反転に頑健な画像圧縮オートエンコーダ（Bit-Flip Robust Compressive Autoencoder，BFR-CAE）を研究するための実験基盤である．
既存研究コード `../autoencoder/`（参照 SHA `769153bd6aac2a4124cd93e85f05186cce64075b`）の計算仕様を，独立した構成で再実装している．

## ディレクトリとファイルの役割

```text
./
├── programs/ex001_div2k_bfr_cae/   # 実験 ex001（DIV2K 学習，Kodak 評価，CAE / BFR-CAE）
│   ├── model.py                    # CAE，二値化 STE，Clip STE，BSC，bpp，load_model
│   ├── data.py                     # DIV2K パッチ，Kodak，合成画像，load_dataloader
│   ├── train.py                    # 損失・指標・iteration/epoch/train，学習 CLI（探索空間 x seed）
│   ├── evaluate.py                 # Kodak（Test）での BER スイープ評価 CLI（Kodak を読むのはここだけ）
│   ├── show_reconstructions.py     # 代表 Kodak 画像の入力・BER=0・BER=p の復元を手法間で並べる（評価と同一マスク）
│   ├── check_matched_runs.py       # order_006 の全 run の BER の適用・2 手法の乱数系列の対応・設定・評価ファイルの検査
│   ├── prepare_continuation.py     # order_007：100 エポックの run を ex0014 へ複製（元は変更しない，100 エポック時点の保存用ファイルを残す）
│   ├── check_continued_runs.py     # order_007：継続学習の再開・ログの引き継ぎ・評価条件・複製元の不変性の検査
│   ├── check_data.py               # Train / Validation / Test の枚数・名前・SHA-256・重複・公式 zip との照合
│   └── compare_reference.py        # 参照実装との数値比較（読み取り専用で import）
├── tests/                          # pytest（test_model.py，test_train.py，test_data.py，test_validation.py，test_bsc_objective.py，test_ber_matched.py，test_continuation.py）
├── visualize_result.ipynb          # outputs/ を走査して seed 平均 ± 標準偏差を描画
├── datasets/raw/                   # DIV2K_train_HR/（800 枚），DIV2K_valid_HR/（100 枚），kodak/（24 枚）（Git 管理外）
├── datasets/download/              # 公式配布元から取得した zip（Git 管理外）
├── outputs/ex0011_div2k_bfr_cae_div2kval/  # 新プロトコル（検証 = DIV2K 公式 Validation）の結果（Git 管理外）
├── outputs/ex0012_div2k_bfr_cae_obj_bsc/   # order_005 の目的関数 x BSC 勾配方式の比較（条件 B / C / D）とコードのスナップショット
├── outputs/ex0013_div2k_bfr_cae_ber_matched/  # order_006 の Train/Test BER 一致条件（Train BER 0.01〜0.09，2 項 / 1 項 XOR）
├── outputs/ex0014_div2k_bfr_cae_ep200/        # order_007 の 200 エポックへの継続学習（Train BER 0.01〜0.10 x 2 手法 x 3 seed）
├── outputs/ex001_div2k_bfr_cae/    # 旧プロトコル（検証 = Kodak，order_001）の結果．変更しない
├── .orders/ .reports/              # 作業指示と作業報告
├── requirements_pytorch.txt        # 依存ライブラリ
└── .ai/                            # 共通規約・エージェント（サブモジュール）
```

## プログラム間の依存関係

```mermaid
flowchart LR
    U[".ai/ai-dev-kit/src/<br/>machine_learning_utils.py<br/>set_seed, ResultLogger"]
    M["model.py<br/>CAE / binarize / clip_ste<br/>bsc / flip_bits / load_model"]
    D["data.py<br/>load_dataloader / kodak_dataset"]
    T["train.py<br/>loss_func / metrics_func<br/>iteration → epoch → train<br/>main (CLI)"]
    E["evaluate.py<br/>evaluate_ber / CLI"]
    C["compare_reference.py"]
    R["../autoencoder/src<br/>(参照実装，読み取り専用)"]
    V["visualize_result.ipynb"]
    O[("outputs/")]

    U --> M & D & T
    M --> T & E & C
    D --> T & E & C
    T --> E & C
    R --> C
    T -->|log.json, *.pth, config.json| O
    E -->|eval_kodak_*.json| O
    C -->|reference_comparison/result.json| O
    O --> V
```

学習の呼び出し関係は `main → train → epoch → iteration → (CAE.forward, bsc, CAE.decode, loss_func, metrics_func)` である．
`train` は探索空間（`SEARCH_SPACE`）の全組み合わせと seed について `itertools.product` で呼び出される．

## 計算仕様

入力画像 $`{\mathbf X} \in [0,1]^{3 \times H \times W}`$ に対し，Encoder $`f`$ が連続潜在 $`{\mathbf Z} = f({\mathbf X}) \in (0,1)^{C \times H/8 \times W/8}`$ を出力し，二値化 $`\hat{\mathbf Z} = {\mathbb 1}[{\mathbf Z} \ge 0.5]`$ を行う（逆伝播は恒等写像とする Straight-Through Estimator（STE））．
通信路は二元対称通信路（Binary Symmetric Channel，BSC）であり，反転マスク $`{\mathbf M} \sim {\rm Bernoulli}(p)`$ により $`\tilde{\mathbf Z} = |\hat{\mathbf Z} - {\mathbf M}|`$ とする．
Decoder $`g`$ の出力は $`\hat{\mathbf X} = {\rm clip}(g(\hat{\mathbf Z}))`$，$`\tilde{\mathbf X} = {\rm clip}(g(\tilde{\mathbf Z}))`$ であり，clip の逆伝播も恒等である．
bpp は $`C (H/8)(W/8) / (HW) = C/64`$ である．

| 手法名（`--methods`） | 目的関数 | 学習時の BER |
| :---: | :---: | :---: |
| `cae` | $`{\rm MSE}({\mathbf X}, \hat{\mathbf X})`$ | （記録用のみ $`p_{\max}`$） |
| `bfr_cae_fixed` | $`({\rm MSE}({\mathbf X}, \hat{\mathbf X}) + {\rm MSE}({\mathbf X}, \tilde{\mathbf X}))/2`$ | 常に $`p_{\max}`$ |
| `bfr_cae_uniform` | 同上 | バッチごとに $`U[0, p_{\max}]`$ |
| `bfr_cae_fixed_xor` | 2 項（同上），BSC の逆伝播は代数的 XOR | 常に $`p_{\max}`$（専用の乱数生成器） |
| `bfr_cae_fixed_flip` | $`{\rm MSE}({\mathbf X}, \tilde{\mathbf X})`$（1 項），BSC の逆伝播は Abs | 常に $`p_{\max}`$（専用の乱数生成器） |
| `bfr_cae_fixed_flip_xor` | 1 項，代数的 XOR | 常に $`p_{\max}`$（専用の乱数生成器） |

BSC の順伝播は両方式で同一である（$`\tilde{\mathbf Z} = |\hat{\mathbf Z} - {\mathbf M}|`$ と $`\hat{\mathbf Z} \odot (1 - {\mathbf M}) + (1 - \hat{\mathbf Z}) \odot {\mathbf M}`$）．
逆伝播は，Abs が $`{\rm sign}(\hat z - m)`$，代数的 XOR が $`1 - 2m`$ である．
`train_mask_rng="dedicated"` の手法は，学習時の反転マスクを `seed * 1_000_003 + 7919` で初期化した専用の乱数生成器から生成し，同一 seed の手法間でデータとマスクの系列が一致する（ログの `train_fp_data` と `train_fp_mask_ones` で確認できる）．

既定の学習条件は参照実装 Notebook と同一である（Adam，学習率 $`10^{-4}`$，ReduceLROnPlateau（factor 0.3，patience 3，監視は検証損失），勾配クリップ 1.0，バッチ 32，パッチ 128，50 エポック，検証 BER $`= p_{\max}`$）．

## データの役割（評価プロトコル）

| プロトコル | Train | Validation（検証損失，ReduceLROnPlateau，best の選択） | Test | 出力先 |
| :---: | :---: | :---: | :---: | :---: |
| `div2k_official_val`（現行） | DIV2K 公式 Train HR（0001–0800） | DIV2K 公式 Validation HR（0801–0900，中央を 8 の倍数に切り出した全体画像，反転マスクは `val_mask_seed` で固定） | Kodak 24 枚（`evaluate.py` のみ） | `outputs/ex0011_div2k_bfr_cae_div2kval/` |
| `legacy_kodak_val`（order_001） | DIV2K Train HR | Kodak | Kodak | `outputs/ex001_div2k_bfr_cae/` |

`train.py` と `load_dataloader` は Kodak を読み込まない．
`train.py` は，既存の run ディレクトリの `config.json` が別プロトコルまたは別設定（エポック数と `num_workers` 以外）であれば，上書きせずに例外を送出する．
`evaluate.py` は既存の `eval_kodak_{last|best}.json` を `--overwrite` なしでは上書きしない．

公式データは https://data.vision.ee.ethz.ch/cvl/DIV2K/ から `DIV2K_train_HR.zip` と `DIV2K_valid_HR.zip` を取得し，`datasets/raw/DIV2K_train_HR/0001.png` … `0800.png`，`datasets/raw/DIV2K_valid_HR/0801.png` … `0900.png` となるよう展開する．
別の場所に置く場合は `--div2k-train-dir`，`--div2k-valid-dir` で指定する．
未配置の場合や，limit を指定せずに枚数が公式（800 / 100 枚）と異なる場合は，取得手順を示して例外を送出する．

## 環境構築

```bash
uv venv .venv_pytorch --python 3.12
uv pip install --python .venv_pytorch/bin/python -r requirements_pytorch.txt --index-strategy unsafe-best-match
.venv_pytorch/bin/python -m ipykernel install --user --name bfr-cae-pytorch
```

動作確認環境は RTX 3090，torch 2.13.0+cu130，Python 3.12 である．
データは `datasets/raw/DIV2K_train_HR/*.png`，`datasets/raw/DIV2K_valid_HR/*.png`，`datasets/raw/kodak/kodim*.png` に配置する．
本環境では，DIV2K_valid_HR は公式 zip から展開した．DIV2K_train_HR と kodak は `../test01/datasets/ex001_bfr_cae/common/` へのシンボリックリンクであり，Train の内容が公式 zip と一致することを `check_data.py` で確認する．

## 実行方法

```bash
# テスト
.venv_pytorch/bin/python -m pytest tests -q

# データ分割の照合（outputs/ex0011_div2k_bfr_cae_div2kval/data_manifest.json）
.venv_pytorch/bin/python programs/ex001_div2k_bfr_cae/check_data.py \
    --train-zip datasets/download/DIV2K_train_HR.zip --valid-zip datasets/download/DIV2K_valid_HR.zip

# 学習（探索空間は train.py の SEARCH_SPACE，CLI 引数か --config の JSON で上書き）
.venv_pytorch/bin/python programs/ex001_div2k_bfr_cae/train.py --methods cae bfr_cae_fixed --seeds 0 1 2
.venv_pytorch/bin/python programs/ex001_div2k_bfr_cae/train.py --config outputs/ex0011_div2k_bfr_cae_div2kval/smoke_config.json --epochs 5
.venv_pytorch/bin/python programs/ex001_div2k_bfr_cae/train.py --div2k-valid-dir /path/to/DIV2K_valid_HR --val-crop 512

# order_003 の本実験（cae / bfr_cae_fixed，seed 0,1,2，50 エポック，バッチ 32）．--parallel で複数条件を同時に学習
.venv_pytorch/bin/python programs/ex001_div2k_bfr_cae/train.py --config outputs/ex0011_div2k_bfr_cae_div2kval/order003_config.json --parallel 2

# order_004 の継続学習（50 → 100 エポック，75 と 100 のチェックポイントを保存）と時点別の評価
.venv_pytorch/bin/python programs/ex001_div2k_bfr_cae/train.py --config outputs/ex0011_div2k_bfr_cae_div2kval/order004_config.json --save-epochs 75 100 --parallel 3
.venv_pytorch/bin/python programs/ex001_div2k_bfr_cae/evaluate.py --run-dir RUN_DIR --which epoch --epoch 75
.venv_pytorch/bin/python programs/ex001_div2k_bfr_cae/evaluate.py --run-dir RUN_DIR --which best --out-name eval_kodak_best_order004.json

# order_005 の新規 3 条件（seed ごとに 3 条件を並列）
.venv_pytorch/bin/python programs/ex001_div2k_bfr_cae/train.py --config outputs/ex0012_div2k_bfr_cae_obj_bsc/order005_config.json \
    --output-root outputs/ex0012_div2k_bfr_cae_obj_bsc --seeds 0 --save-epochs 50 75 100 --parallel 3

# order_006 の Train BER 0.01〜0.09 x 2 手法 x 3 seed（Train BER ごとに 6 run を並列数 3 で学習）と，学習済み run の Kodak 評価
outputs/ex0013_div2k_bfr_cae_ber_matched/run_order006.sh     # train.py --config order006_config.json --train-ber-max {b} --parallel 3
outputs/ex0013_div2k_bfr_cae_ber_matched/eval_order006.sh    # evaluate.py --which last / best（eval_kodak_epoch100.json，eval_kodak_best_ep100.json）
.venv_pytorch/bin/python programs/ex001_div2k_bfr_cae/check_matched_runs.py   # 60 run（Train BER 0.1 は order_005 の B / D）の検査

# order_007 の継続学習（100 → 200 エポック）．複製 → 学習（並列数 3，150 / 200 のチェックポイントを保存）→ 評価 → 検査
.venv_pytorch/bin/python programs/ex001_div2k_bfr_cae/prepare_continuation.py   # 複製済みの run は照合のみ（再実行してよい）
outputs/ex0014_div2k_bfr_cae_ep200/run_order007.sh    # train.py --config order007_config.json --train-ber-max {b} --parallel 3 --save-epochs 150 200
outputs/ex0014_div2k_bfr_cae_ep200/eval_order007.sh   # evaluate.py --which epoch --epoch 100 / 150 / 200，--which best（eval_kodak_best_ep200.json）
.venv_pytorch/bin/python programs/ex001_div2k_bfr_cae/check_continued_runs.py

# 代表画像の比較図
.venv_pytorch/bin/python programs/ex001_div2k_bfr_cae/show_reconstructions.py --run-dirs RUN_DIR_CAE RUN_DIR_BFR --out-dir OUT_DIR

# 評価（学習後に Kodak で実行．run ディレクトリ内に eval_kodak_{last|best}.json を保存）
.venv_pytorch/bin/python programs/ex001_div2k_bfr_cae/evaluate.py --run-dir outputs/ex0011_div2k_bfr_cae_div2kval/cae/lc128_lr0.0001_ber0.1_bs32/0 --which last
.venv_pytorch/bin/python programs/ex001_div2k_bfr_cae/evaluate.py --run-dir outputs/ex0011_div2k_bfr_cae_div2kval/cae/lc128_lr0.0001_ber0.1_bs32/0 --which best

# 参照実装との数値比較
.venv_pytorch/bin/python programs/ex001_div2k_bfr_cae/compare_reference.py --ref-dir ../autoencoder \
    --out outputs/ex0011_div2k_bfr_cae_div2kval/reference_comparison

# 可視化
.venv_pytorch/bin/jupyter nbconvert --to notebook --execute --inplace visualize_result.ipynb
```

`train.py` は，`last_checkpoint.pth` のエポック数が指定以上ならその条件をスキップし（既存 run の再利用），`--save-epochs` で指定したエポックの完全なチェックポイントを `checkpoint_epoch{NNN}.pth` として残し，再開の履歴を `config.json` の `run_history` に記録する．未満なら重み・最適化手法・スケジューラ・乱数状態を復元して再開する．

## 実験結果の保存場所

```text
outputs/ex0011_div2k_bfr_cae_div2kval/{method}/lc{C}_lr{lr}_ber{p_max}_bs{B}/{seed}/
    config.json            # 全ハイパーパラメータ，protocol，git（実行時のコミットと未コミット変更），data_split（Train / Validation の枚数・先頭末尾のファイル名）
    log.json               # エポックごとの train_* / val_* 指標（val_* は DIV2K Validation，エポック 0 は学習前）
    best_model.pth         # DIV2K Validation の損失が最小のエポックの重み（state_dict）
    last_checkpoint.pth    # 最終エポックの model / optimizer / scheduler / epoch / best_epoch / best_val_loss / rng
    eval_kodak_{last|best}.json  # evaluate.py の結果（使用チェックポイントとエポック，分割，学習設定，Test 画像一覧，画像ごとの値）
outputs/ex0011_div2k_bfr_cae_div2kval/data_manifest.json       # check_data.py の出力
outputs/ex0011_div2k_bfr_cae_div2kval/validation_reproducibility.json
outputs/ex0011_div2k_bfr_cae_div2kval/reference_comparison/result.json
outputs/{実験名}/figures/{FIG_TAG}/   # visualize_result.ipynb の出力（図，train_summary.csv，kodak_ber_sweep_{評価ラベル}.csv．変数 MATCHED を指定すると Train/Test BER 一致条件の解析セルを実行する）
outputs/ex001_div2k_bfr_cae/  # 旧プロトコル（order_001）の結果（変更しない）
outputs/ex0013_div2k_bfr_cae_ber_matched/{method}/lc128_lr0.0001_ber{p}_bs32/{seed}/   # order_006（p = 0.01〜0.09）．p = 0.1 は ex0012 の run を参照する
outputs/ex0013_div2k_bfr_cae_ber_matched/matched_runs_check.json  # check_matched_runs.py の出力
outputs/ex0013_div2k_bfr_cae_ber_matched/code_snapshot/           # 学習開始時のコミット，未コミット状態，SHA-256，ライブラリ版
outputs/ex0013_div2k_bfr_cae_ber_matched/figures/order006_matched_ber_ep100/  # 一致 BER の主図，Train BER 別スイープ，ヒートマップ，seed 対応差，収束の表
outputs/ex0014_div2k_bfr_cae_ep200/{method}/lc128_lr0.0001_ber{p}_bs32/{seed}/   # order_007（p = 0.01〜0.1，200 エポック）
    seeded_from.json                     # 複製元の run と，複製時の各ファイルの SHA-256
    checkpoint_epoch{100,150,200}.pth    # 100 は複製した 100 エポック時点，150 / 200 は継続学習で保存
    best_model_ep100.pth，log_ep100.json，config_ep100.json   # 100 エポック時点の保存用（継続学習で上書きしない）
    eval_kodak_epoch{100,150,200}.json，eval_kodak_best_ep200.json   # Kodak 評価（mask_seed 0，Test BER 0.00〜0.10）
outputs/ex0014_div2k_bfr_cae_ep200/source_sha256_before_order007.txt   # 継続前の ex0012 / ex0013 の全ファイルの SHA-256
outputs/ex0014_div2k_bfr_cae_ep200/continued_runs_check.json           # check_continued_runs.py の出力
outputs/ex0014_div2k_bfr_cae_ep200/figures/order007_ep200/             # 100 / 150 / 200 エポックの比較図と表（EPOCH_COMPARE 指定時）
```

## 文書・設定ファイルと Git 管理

- 作業報告は `.reports/report_{n:03}.md`，作業指示は `.orders/order_{n:03}.md` に保存する．
- `.reports/report_008.md` は追加技術（Residual Block，ビット反転感度正則化，誤り局所化正則化，潜在コンテキスト復号，誤り耐性型 VQ）の先行研究調査と実験計画であり，実装・学習は伴わない．
- `.reports/report_009.md` は改良候補 α の広範な探索（14 候補の比較，先行研究との対応，優先順位付きの 8 案，学習を伴わない予備実験 P1〜P3 の提案）であり，実装・学習は伴わない．
- `datasets/`，`outputs/`，`.venv_*/`，`tokens.json` は `.gitignore` で除外している．
- `tokens.json`（Gemini API キー）は `.ai/ai-agent/` の実行に必要であるが，現時点では存在しない．
- 参照実装 `../autoencoder/` は読み取り専用で扱い，変更しない．
- `git add`，`git commit`，`git push` はユーザーの明示的な指示がある場合にのみ実行する．学習に未コミットのコードを用いた場合は，各実験ディレクトリの `code_snapshot/` に基準コミット，差分，SHA-256 を保存する．

## 再現性に関する注意

DataLoader の `num_workers` は，データ拡張（RandomCrop と反転）の乱数をワーカーへ割り当てる方法を決めるため，値が変わると同じ seed でも学習データの実現値が変わる．
`num_workers` は run の同一性の判定（`_run_signature`）には含めていないため，比較する run 間では同じ値（既定 8）を用いる．
また，永続ワーカー内部の乱数状態はチェックポイントに保存されないため，`num_workers > 0` で途中から再開した場合，再開後のデータ拡張の実現値は中断しなかった場合と異なる（同じチェックポイントからの再開は決定論的である）．
`outputs/ex0011_div2k_bfr_cae_div2kval/snapshots/order003_epoch050/` は order_004 で継続する前の 50 エポック時点の状態（読み取り専用）であり，各 run ディレクトリの `eval_kodak_last.json` と `eval_kodak_best.json` は order_003 時点（50 エポック以前）の評価である．
`outputs/ex0014_div2k_bfr_cae_ep200/` の run は `ex0012`，`ex0013` の 100 エポックの run の複製から継続したものであり，元の run は変更していない．100 エポック時点の評価（`eval_kodak_epoch100.json`）は複製したチェックポイントを再評価したもので，元の評価と一致することを `check_continued_runs.py` で確認する．
