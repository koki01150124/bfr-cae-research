# bfr-cae-research

潜在ビット列のビット反転に頑健な画像圧縮オートエンコーダ（Bit-Flip Robust Compressive Autoencoder，BFR-CAE）を研究するための実験基盤である．
既存研究コード `../autoencoder/`（参照 SHA `769153bd6aac2a4124cd93e85f05186cce64075b`）の計算仕様を，独立した構成で再実装している．
実験 ex002 では，実数潜在の Autoencoder の特徴量をベクトルパターンの和で近似して二値フラグを送る方式（BP-AE）を，シンプルな畳み込み Autoencoder で検証する．
実験 ex003 では，同じ方式（VP-CAE）の Encoder と Decoder を Theis et al.（ICLR 2017）の CAE と同じ構造にし，3 層構造と比べて Kodak24 で評価する．Theis らの CAE は別プロジェクトの再現実装 `/home/user/workspace/theis-cae` を読み取り専用で用いる．

## ディレクトリとファイルの役割

```text
./
├── programs/ex001_div2k_bfr_cae/   # 実験 ex001（DIV2K 学習，Kodak 評価，CAE / BFR-CAE）
│   ├── model.py                    # CAE，CAEBerCond（order_012 の C10：BER を FiLM で条件入力する Decoder），二値化 STE，Clip STE，BSC，bpp，load_model
│   ├── data.py                     # DIV2K パッチ，Kodak，合成画像，load_dataloader
│   ├── train.py                    # 損失・指標・iteration/epoch/train，学習 CLI（探索空間 x seed）
│   ├── evaluate.py                 # Kodak（Test）での BER スイープ評価 CLI（Kodak を読むのはここだけ）
│   ├── show_reconstructions.py     # 代表 Kodak 画像の入力・BER=0・BER=p の復元を手法間で並べる（評価と同一マスク）
│   ├── check_matched_runs.py       # order_006 の全 run の BER の適用・2 手法の乱数系列の対応・設定・評価ファイルの検査
│   ├── prepare_continuation.py     # order_007：100 エポックの run を ex0014 へ複製（元は変更しない，100 エポック時点の保存用ファイルを残す）
│   ├── check_continued_runs.py     # order_007：継続学習の再開・ログの引き継ぎ・評価条件・複製元の不変性の検査
│   ├── probe_common.py             # order_010：予備実験の共通部品（対象モデル，DIV2K の分割，評価マスク，ビット単位の検出指標）
│   ├── probe_reencode.py           # order_010 P1：再符号化の不一致による反転ビットの推定と簡易補正（学習なし）
│   ├── flip_detector.py            # order_010 P2：B0 を固定した小規模な反転検出 CNN の学習と評価
│   ├── probe_single_flip.py        # order_010 P3：1 ビット反転の誤差の空間的な広がりとチャネル別の感度
│   ├── evaluate_valid.py           # order_011 以降：DIV2K Validation での BER スイープ評価と代表画像の保存（Kodak は読まない．--cond で C10 の Decoder に渡す p を変更）
│   ├── check_data.py               # Train / Validation / Test の枚数・名前・SHA-256・重複・公式 zip との照合
│   └── compare_reference.py        # 参照実装との数値比較（読み取り専用で import）
├── programs/ex002_div2k_ae_binary_pattern/   # 実験 ex002（order_013：BP-AE．DIV2K 学習・評価，Kodak は不使用）
│   ├── model.py                    # SimpleAE（通常 AE：mode="real"，二値 CAE：mode="binary"），load_model，import_ex001
│   ├── data.py                     # ex001 の load_dataloader の再利用，反射パディングと切り戻し，特徴量用パッチ，潜在と行列の変換
│   ├── train.py                    # 通常 AE と二値 CAE の学習（loss_func / metrics_func / iteration / epoch / train）
│   ├── features.py                 # 通常 AE の Encoder による特徴量行列 Z（学習用と held-out）の抽出と統計量
│   ├── patterns.py                 # ベクトルパターン V と二値フラグ A の交互最適化（V：最小二乗，A：Binary Coordinate Descent）と推論
│   ├── evaluate.py                 # DIV2K Validation 100 枚での評価（画質，bpp，スパース率，潜在の誤差，符号化・復号時間，復元 PNG）
│   └── qualitative.py              # 代表画像の事前選定，横並びの比較図，拡大比較図
├── programs/slides/                # 発表スライドの作成．make_*.py は図と数値（.venv_pytorch），build_*.py はスライドの組み立て（.ai/pptx-render/.venv_render）
│   ├── make_bp_ae_figures.py，build_bp_ae_slides.py，build_bcd_supplement_slides.py   # 2026-12-01 の発表（order_013〜014）
│   ├── build_vpcae_full_slides.py，build_vpcae_method_slides.py，build_vq_slides.py，make_v_init_numbers.py   # 2026-12-03 の発表
│   ├── make_ex003_figures.py，build_ex003_slides.py   # 2026-12-07 の発表（order_016，report_016）
│   └── make_ex017_figures.py，build_ex017_slides.py   # 2026-12-08 の発表（order_017，report_017）
├── slides/                         # 発表スライド（pptx と，pptx-render で描画した PDF）．発表日ごとのフォルダに置く
│   ├── 20261201_bp_ae/             # slides_bp_ae_20261201，slides_vpcae_bcd_supplement_20261201
│   ├── 20261203_vpcae/             # slides_vpcae_20261203，slides_vpcae_method_20261203，slides_vq_20261203
│   ├── 20261207_vpcae_theis/       # slides_vpcae_theis_20261207（Theis 構造との比較）
│   └── 20261208_vpcae_ood/         # slides_vpcae_ood_20261208（学習していない種類の画像での評価）
├── tests/                          # pytest（test_model.py，test_train.py，test_data.py，test_validation.py，test_bsc_objective.py，test_ber_matched.py，test_continuation.py，test_probe.py，test_c9.py，test_c10.py，test_bp_ae.py）
├── visualize_result.ipynb          # outputs/ を走査して seed 平均 ± 標準偏差を描画
├── datasets/raw/                   # DIV2K_train_HR/（800 枚），DIV2K_valid_HR/（100 枚），kodak/（24 枚）（Git 管理外）
├── datasets/download/              # 公式配布元から取得した zip（Git 管理外）
├── outputs/ex0011_div2k_bfr_cae_div2kval/  # 新プロトコル（検証 = DIV2K 公式 Validation）の結果（Git 管理外）
├── outputs/ex0012_div2k_bfr_cae_obj_bsc/   # order_005 の目的関数 x BSC 勾配方式の比較（条件 B / C / D）とコードのスナップショット
├── outputs/ex0013_div2k_bfr_cae_ber_matched/  # order_006 の Train/Test BER 一致条件（Train BER 0.01〜0.09，2 項 / 1 項 XOR）
├── outputs/ex0014_div2k_bfr_cae_ep200/        # order_007 の 200 エポックへの継続学習（Train BER 0.01〜0.10 x 2 手法 x 3 seed）
├── outputs/ex0015_div2k_bfr_cae_probe/        # order_010 の予備実験 P1〜P3（B0 の 200 エポックのモデルを読み取りのみで使用）
├── outputs/ex0016_div2k_bfr_cae_c9/           # order_011 の C9（自己蒸留）と C13（2 項損失の重み）の比較（B0 を同条件で再学習）
├── outputs/ex0017_div2k_bfr_cae_c10/          # order_012 の C10（BER 条件付き Decoder，oracle）．A：複数 BER の B0，B：C10，C：定数入力の対照
├── outputs/ex002_div2k_ae_binary_pattern/     # order_013 の BP-AE（通常 AE，二値 CAE，BP-AE，参考：ex001 の CAE）
├── programs/ex003_kodak_vpcae_theis/        # 実験 ex003（order_016：Theis 構造と 3 層構造の VP-CAE．Kodak24 で評価）
│   ├── common.py                   # 保存先，外部モジュール（theis-cae，ex002）の別名での読み込み（load_external），TF32 の切り替え
│   ├── model.py                    # TheisAE（再現実装の Encoder / Decoder），ThreeLayerAE（ex002 の層構成），load_model，load_cae_as_ae
│   ├── data.py                     # 再現実装の DataLoader と前処理済み DIV2K / Kodak24 の再利用，検証パッチ，特徴量用パッチ
│   ├── train.py                    # AE の学習（MSE，1,000,000 更新，検証 PSNR の停滞で学習率を 1 度下げる．Process による並列実行）
│   ├── vpcae.py                    # prelim（V の設定の予備実験），check（設定の確認），run（V の学習，Kodak24 / DIV2K Validation の評価）
│   ├── baselines_check.py          # 再現実装の指標と JPEG / JPEG 2000 の符号化との一致の確認，目標 bpp での JPEG / JPEG 2000
│   ├── figures.py                  # Figure 4 形式の曲線，数値の表，Figure 5 形式の復元画像の比較
│   ├── ae_only.py                  # 量子化なしの AE の Kodak24 の評価と復元画像の図（全 24 枚）
│   ├── ood_data.py                 # order_017：学習していない種類の評価セット（図形，乱数画像の合成，SYNLA Plus，SCID）の作成
│   ├── ood_eval.py                 # order_017：AE 単体と VP-CAE（0.5，1.0，2.0 bpp）の評価セットごとの評価
│   └── ood_figures.py              # order_017：評価セットごとの図と表
├── outputs/ex003_kodak_vpcae_theis/           # order_016 の AE，予備実験，VP-CAE の評価，図と表
├── programs/ex0031_kodak_vpcae_theis_large_dt/  # 実験 ex0031（order_018：D̃ を 384〜3072 に増やした VP-CAE．ex003 のモジュールを import して使う）
│   ├── large_dt.py                 # check（D̃ = 192 で ex003 との一致の確認），run（V の学習，Kodak24 と検証パッチの評価）
│   ├── diagnosis.py                # multi_init（BCD の初期値 5 通りの比較），noise（同じ大きさのガウスノイズとの比較）
│   └── plots.py                    # D̃ と近似誤差・画質の図，誤差と PSNR の図，診断の図，復元画像の比較
├── outputs/ex0031_kodak_vpcae_theis_large_dt/  # order_018 の V，評価，診断，図と表
├── programs/ex004_div2k_vpcae_e2e/  # 実験 ex004（order_019：BCD を順伝播に含む VP-CAE の End-to-End 学習．z ≈ Va，μ なし，D̃ = 128）
│   ├── ext.py                      # ex003，ex0031，ex002 のモジュールを別名で読み込む（同名ファイルの衝突を避ける）
│   ├── model.py                    # VPCAE（Theis 構造の AE + パターン V．順伝播で BCD，z への勾配は STE）
│   ├── data.py                     # ex003 の data.py をそのまま用いる
│   ├── train.py                    # End-to-End の学習（損失 MSE + β 相対誤差，200,000 更新，再開可能）．--trial で試走
│   ├── evaluate.py                 # baseline（2 段階の手順：ex003 の AE の後に μ なしで V を学習），e2e（学習したモデルの評価），ae_only（量子化なしの診断）
│   └── figures.py                  # 学習曲線，相対誤差，‖z‖ と ‖v‖ の推移，AE 単体と VP-CAE の比較，復元画像，比較の表
├── outputs/ex004_div2k_vpcae_e2e/  # order_019 の比べる基準，試走，学習，評価
├── programs/ex0032_kodak_vpcae_structure/  # 実験 ex0032（order_020：ex003 の AE を固定し，表し方を変えた VP-CAE と固定長のスカラー量子化）
│   ├── ext.py                      # ex003，ex0031，ex002 のモジュールを別名で読み込む（ex004 の ext.py と同じ．ex005 からも用いる）
│   ├── vpcodecs.py                 # 符号化器：VPCodec（単段），MultiStageCodec（多段），SplitCodec（主成分に回転して組ごと），ScalarQuantCodec（Lloyd-Max）
│   └── structure.py                # 条件ごとに符号化器を学習し，Kodak24 と検証パッチで評価（run_condition は ex005 からも用いる）
├── outputs/ex0032_kodak_vpcae_structure/  # order_020 の {sq,single,multistage_S2,multistage_S4,split_G4,split_G4_S2}/bpp{1,2}/0/
├── programs/ex005_div2k_ae_noise/  # 実験 ex005（order_020：特徴量にノイズを加えた AE の追加学習）
│   ├── model.py                    # NoisyAE（z + N(0, ρ/D · mean‖z‖²)）
│   ├── data.py                     # ex003 の data.py をそのまま用いる
│   ├── train.py                    # ex003 の AE から追加学習（ρ = 0.03，0.1．異常の自動判定で停止）．--trial で試走
│   ├── evaluate.py                 # 学習した AE で特徴量を作り，2 bpp の単段と 2 段の VP を評価．AE 単体の画質も評価
│   └── figures.py                  # ex0032 と ex005 の図と表（bpp と PSNR・SSIM，学習曲線，復元画像）
├── outputs/ex005_div2k_ae_noise/   # order_020 の学習（ae_noise/），評価（vpcae/），図と表（figures/）
├── programs/ex006_kodak_bsc_2bpp/  # 実験 ex006（order_021：5 手法のビット反転への強さ．2 bpp，Kodak24，BSC．学習は行わない）
│   ├── ext.py                      # ex003，ex001 と theis-cae（再現実装）のモジュールを別名で読み込む（読み取りのみ）
│   ├── channel.py                  # BER の一覧，mask_seed，反転マスクの生成（固定長は (128,h,w)，可変長はデータ部のビット列），バイト列の反転
│   ├── methods.py                  # 5 手法の encode / receive / decode：VPCAE，BinaryCAE（二値 CAE と BFR-CAE），TheisCAE（robust_decode），JPEG
│   ├── bitflip.py                  # BER スイープ（11 点 × mask_seed 5 または 20）．VP-CAE の V（μ なし）の学習と保存も行う
│   ├── single_flip.py              # 1 ビットだけを反転したときの影響（固定長は窓を切り出して復号，可変長は全体を復号）
│   └── figures.py                  # BER と画質の曲線，誤りの検出率，1 ビットの影響の分布，復元画像の比較，表
├── outputs/ex006_kodak_bsc_2bpp/   # order_021 の {vpcae,cae,binary_cae,bfr_cae,jpeg}/{seed}/ と figures/
├── programs/ex007_div2k_theis_binary_cae/  # 実験 ex007（order_022：学習量と構造をそろえた二値 CAE と VP-CAE の比較．0.25，0.5，1，2 bpp，3 seed．order_028 で 0.75，1.5 bpp を追加）
├── programs/ex008_div2k_vpcae_decoder_ft/  # 実験 ex008（order_030：Encoder と V を固定した VP-CAE の Decoder の追加学習．2 bpp，seed 0）
│   ├── ext.py                      # ex003，ex0031，ex002 などのモジュールを別名で読み込む（読み取りのみ）
│   ├── model.py                    # TheisBinaryCAE（Theis 構造 + GroupNorm，Sigmoid，二値化（STE））
│   ├── train.py                    # 二値 CAE の学習（1,000,000 更新，早期終了なし，再開可能．ex003 の学習ループを用いる）．--trial で試走
│   ├── evaluate.py                 # VP-CAE の V の学習と，2 手法の Kodak24 の評価（--part vp|binary|all）
│   ├── evaluate_best.py            # 検証 PSNR が最高の重みの評価と，最後の重み・VP-CAE との比較の表
│   └── figures.py                  # 学習曲線，レート・歪み曲線，画像ごとの比較，復元画像，表
├── outputs/ex007_div2k_theis_binary_cae/  # order_022 の binary_cae/，vpcae/，figures/
├── outputs/ex008_div2k_vpcae_decoder_ft/  # order_030 の decoder_ft/，figures/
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

実験 ex002（`programs/ex002_div2k_ae_binary_pattern/`）の依存関係を次に示す．ex001 の `data.py` と `model.py` は，同名のモジュールとの衝突を避けるため `model.import_ex001` で別名（`ex001_data`，`ex001_model`）として読み取り専用で読み込む．

```mermaid
flowchart LR
    X1["ex001 data.py / model.py<br/>(読み取り専用)"]
    M2["model.py<br/>SimpleAE / load_model"]
    D2["data.py<br/>load_dataloader / pad / rows"]
    T2["train.py<br/>AE・CAE の学習"]
    F2["features.py<br/>Z の抽出"]
    P2["patterns.py<br/>交互最適化 / BCD / encode"]
    E2["evaluate.py<br/>DIV2K Validation の評価"]
    Q2["qualitative.py<br/>比較図"]
    O2[("outputs/ex002_*")]
    X1 --> M2 & D2
    M2 --> T2 & F2 & E2
    D2 --> T2 & F2 & E2 & Q2
    T2 -->|checkpoint_epoch100.pth| F2
    F2 -->|features.pt| P2
    P2 -->|patterns.pt| E2
    E2 -->|eval/*.json, recon/*.png| Q2
    T2 & P2 & E2 & Q2 --> O2
    O2 --> V2["visualize_result.ipynb（BP_CFG）"]
```

実験 ex003（`programs/ex003_kodak_vpcae_theis/`）の依存関係を次に示す．再現実装（theis-cae）と ex002 のモジュールは，同名モジュールとの衝突を避けるため `common.load_external` で別名として読み取り専用で読み込む．DataLoader のワーカは fork で起動する（別名のモジュールを引き継ぐため）．

```mermaid
flowchart LR
    TC["theis-cae model / data / metrics / baselines<br/>(読み取り専用)"]
    X2["ex002 model / patterns<br/>(読み取り専用)"]
    C3["common.py<br/>load_external"]
    M3["model.py<br/>TheisAE / ThreeLayerAE"]
    D3["data.py"]
    T3["train.py<br/>AE の学習"]
    V3["vpcae.py<br/>prelim / check / run"]
    B3["baselines_check.py"]
    F3["figures.py"]
    O3[("outputs/ex003_*")]
    TC & X2 --> C3 --> M3 & D3
    M3 & D3 --> T3 & V3
    T3 -->|final_model.pth| V3
    V3 -->|kodak/per_image.csv, recon/*.png| F3
    B3 --> F3
    T3 & V3 & B3 & F3 --> O3
    O3 --> V4["visualize_result.ipynb（EX3_CFG）"]
```

BP-AE の処理は `通常 AE の学習（train.py）→ 特徴量の抽出（features.py）→ V の学習（patterns.py．反復ごとに BCD で A を更新し，最小二乗で V を更新）→ 評価（evaluate.py．画像ごとに Encoder → BCD → Va → Decoder）` の順である．

実験 ex0031（`programs/ex0031_kodak_vpcae_theis_large_dt/`）は，ex003 のディレクトリを `sys.path` に加えて `vpcae.py`，`data.py`，`model.py`，`common.py` を import し，ex003 の AE（Theis 構造），学習特徴量，予備実験の設定（`prelim/choice.json`）を読み取りだけで使う．`large_dt.py` が V の学習と評価を行い，`diagnosis.py` と `plots.py` は `large_dt.py` の関数と保存された結果を用いる．ex003 のファイルと出力は変更しない．

実験 ex004（`programs/ex004_div2k_vpcae_e2e/`）は，ex003 と同じ名前のファイル（`data.py`，`model.py`，`train.py`）を持つため，`ext.py` が ex003 の `common.load_external` を用いて ex003 の `model.py`，`data.py`，`vpcae.py`，ex0031 の `large_dt.py`，ex002 の `patterns.py` を別名で読み込み，読み込み後に `sys.path` から ex003 と ex002 のディレクトリを取り除く．VP-CAE の定式化は山富先輩の資料どおり $`\mathbf z \approx \mathbf V \mathbf a`$（チャネル平均 $`\boldsymbol\mu`$ なし）である．`train.py` は Encoder，Decoder，$`\mathbf V`$ をランダムな初期値から同時に学習し，順伝播の中で BCD（ex002 の `patterns.encode`）により $`\mathbf a`$ を求める．`evaluate.py` は ex0031 の `evaluate_kodak` と ex003 の `patch_psnr` で評価する．ex003，ex0031，ex002 のファイルと出力は変更しない．

実験 ex006（`programs/ex006_kodak_bsc_2bpp/`）は，学習を行わず，学習済みの 5 手法を同じ 2 元対称通信路（BSC）に通して比べる．`ext.py` が ex003（AE，BCD，Kodak の読み込み），ex001（二値 CAE / BFR-CAE の `CAE` クラス），theis-cae（CAE，レンジ符号，JPEG のバイト数の数え方，指標）を別名で読み込む．`methods.py` の各手法は `encode`（画像 → 符号）→ `receive`（`channel.py` のマスクで反転）→ `decode`（符号 → 画像）の同じ形を持つ．固定長の 3 手法は同じ (mask_seed, BER, 画像) で同一の (128, h, w) のマスクを用いる．可変長の 2 手法はヘッダを誤りなく届くものとし，データ部だけを反転する．CAE の復号器（constriction）は矛盾を検出すると例外で止まるため，`robust_decode` が検出までの係数を使い，残りを各チャネルの最頻値で埋める．

```mermaid
flowchart LR
    EXT["ext.py<br/>ex003 / ex001 / theis-cae"] --> MT["methods.py<br/>VPCAE / BinaryCAE / TheisCAE / JPEG"]
    CH["channel.py<br/>BER・mask_seed・マスク"] --> MT
    MT --> BF["bitflip.py<br/>BER スイープ"]
    MT --> SF["single_flip.py<br/>1 ビットの反転"]
    BF -->|sweep.csv, examples/| FG["figures.py"]
    SF -->|single_flip.csv, single_examples/| FG
    FG --> O6[("outputs/ex006_*/figures")]
```

実験 ex007（`programs/ex007_div2k_theis_binary_cae/`）は，ex003 の AE と学習ループを再利用し，二値 CAE だけを新たに学習する．

```mermaid
flowchart LR
    AE[("ex003 の AE と特徴量")] --> EVP["evaluate.py --part vp（V の学習，BCD）"]
    T3["ex003 の data.py / train.py"] --> TR["train.py（TheisBinaryCAE）"]
    TR --> EB["evaluate.py --part binary / evaluate_best.py"]
    EVP --> F7["figures.py"]
    EB --> F7
    F7 --> O7[("outputs/ex007_*/figures")]
```

実験 ex008（`programs/ex008_div2k_vpcae_decoder_ft/`）は，ex003 の Encoder と ex007 の V を固定し，Decoder だけを学習する．学習規則と評価には ex007 の関数を用いる（`ft_common.py` で読み込む）．

```mermaid
flowchart LR
    E3[("ex003 の AE")] --> M8["model.py（DecoderFTVPCAE）"]
    V7[("ex007 の V")] --> M8
    M8 --> T8["train.py（BCD を含む forward，Decoder だけを更新）"]
    T8 --> EV8["evaluate.py（before / final / best，ビット列の一致を確認）"]
    EV8 --> F8["figures.py"]
    B7[("ex007 の二値 CAE の結果")] --> F8
    F8 --> O8[("outputs/ex008_*/figures")]
```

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
| ex002（order_013） | DIV2K 公式 Train HR（AE / CAE の学習．Z は 0001–0700，held-out 特徴量は 0701–0800） | DIV2K 公式 Validation HR（学習中の検証は中央切り出し，最終評価は画像全体を反射パディング） | なし（Kodak は不使用） | `outputs/ex002_div2k_ae_binary_pattern/` |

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

# order_010 の予備実験（DIV2K Validation で評価．Kodak は用いない．結果が存在する条件はスキップ）
.venv_pytorch/bin/python programs/ex001_div2k_bfr_cae/probe_reencode.py      # P1（B0 の Train BER 0.05 / 0.10 x seed 0〜2）
.venv_pytorch/bin/python programs/ex001_div2k_bfr_cae/flip_detector.py --parallel 2   # P2（幅 64）．--width 128 --seeds 0 で補助
.venv_pytorch/bin/python programs/ex001_div2k_bfr_cae/probe_single_flip.py   # P3（B0 と参照の CAE）
outputs/ex0015_div2k_bfr_cae_probe/run_order010.sh   # P2 と P3 の一括実行（P3 は P1 の終了後）

# order_011 の C9 / C13（条件は train.py の PRESETS．出力は outputs/ex0016_div2k_bfr_cae_c9/）
.venv_pytorch/bin/python programs/ex001_div2k_bfr_cae/train.py --preset order011_screening --parallel 3 --save-epochs 100          # スクリーニング（seed 0，100 エポック）
.venv_pytorch/bin/python programs/ex001_div2k_bfr_cae/train.py --preset order011_screening_lam0.003 --parallel 2 --save-epochs 100 # λ = 0.003 の追加
.venv_pytorch/bin/python programs/ex001_div2k_bfr_cae/train.py --preset order011_main --parallel 3 --save-epochs 100 200            # 本実験（seed 0〜2，200 エポック．seed 0 は再開）
.venv_pytorch/bin/python programs/ex001_div2k_bfr_cae/evaluate_valid.py --root outputs/ex0016_div2k_bfr_cae_c9 --epoch 200 --parallel 3   # 評価済みの run はスキップ

# order_012 の C10（条件は train.py の PRESETS．出力は outputs/ex0017_div2k_bfr_cae_c10/．学習 BER は {0, 0.01, …, 0.1} からミニバッチごとに一様抽出）
.venv_pytorch/bin/python programs/ex001_div2k_bfr_cae/train.py --preset order012_screening --parallel 3 --save-epochs 100       # スクリーニング（A / B / C，seed 0，100 エポック）
.venv_pytorch/bin/python programs/ex001_div2k_bfr_cae/train.py --preset order012_main --parallel 3 --save-epochs 100 200         # 本実験（seed 0〜2，200 エポック．seed 0 は再開）
.venv_pytorch/bin/python programs/ex001_div2k_bfr_cae/evaluate_valid.py --root outputs/ex0017_div2k_bfr_cae_c10 --epoch 200 --parallel 3 \
    --cond true fixed:0 fixed:0.05 fixed:0.1 reverse   # true 以外は C10（cond_mode = ber）のみ．同じ受信ビット列で Decoder の p だけを変える

# order_013 の BP-AE（出力は outputs/ex002_div2k_ae_binary_pattern/．run_main.sh はパターン学習から評価までの一括実行）
.venv_pytorch/bin/python programs/ex002_div2k_ae_binary_pattern/train.py --parallel 2       # 通常 AE と二値 CAE（seed 0，100 エポック）
.venv_pytorch/bin/python programs/ex002_div2k_ae_binary_pattern/features.py                 # 特徴量行列 Z の抽出
.venv_pytorch/bin/python programs/ex002_div2k_ae_binary_pattern/patterns.py --tag prelim_v0.125_bern --n-train 10000 --v-scale 0.125 --lambda-primes 0 0.01   # 予備実験（初期化の比較）
.venv_pytorch/bin/python programs/ex002_div2k_ae_binary_pattern/patterns.py --tag main --n-train 100000 --v-scale 0.125 --a-init bernoulli --infer-init bernoulli
.venv_pytorch/bin/python programs/ex002_div2k_ae_binary_pattern/patterns.py --tag main_v0.0156 --n-train 100000 --v-scale 0.015625 --infer-init bernoulli --lambda-primes 0   # 補助条件
.venv_pytorch/bin/python programs/ex002_div2k_ae_binary_pattern/evaluate.py --tag main --extra main_v0.0156:0
.venv_pytorch/bin/python programs/ex002_div2k_ae_binary_pattern/qualitative.py select         # 代表画像の事前選定（評価前に実行）
.venv_pytorch/bin/python programs/ex002_div2k_ae_binary_pattern/qualitative.py figures --tag main --extra "bp_main_v0.0156_lam0:BP-AE (V init ×2/128)"   # 拡大図のみ再作成は zoom

# order_016 の ex003（Theis 構造と 3 層構造の VP-CAE．出力は outputs/ex003_kodak_vpcae_theis/）
.venv_pytorch/bin/python -m pytest tests/test_ex003.py -q                                   # 再現実装との一致などのテスト
.venv_pytorch/bin/python programs/ex003_kodak_vpcae_theis/baselines_check.py                # 再現実装の指標・JPEG / JPEG 2000 との一致の確認
outputs/ex003_kodak_vpcae_theis/run_train.sh                                                # AE の学習（2 構造 × seed 0〜2，6 並列．中断後は同じコマンドで再開）
.venv_pytorch/bin/python programs/ex003_kodak_vpcae_theis/vpcae.py prelim                   # V の設定の予備実験（再現 CAE の Encoder / Decoder）
outputs/ex003_kodak_vpcae_theis/run_after_train.sh                                          # 学習の終了を待ち，check → run → figures を実行
.venv_pytorch/bin/python programs/ex003_kodak_vpcae_theis/ae_only.py                       # 量子化なしの AE の評価と復元画像の図（評価済みの AE は再計算しない）
.venv_pytorch/bin/python programs/ex003_kodak_vpcae_theis/ood_data.py                      # order_017：評価セットの作成（SCID は datasets/raw/scid/ に手動で置いた場合のみ）
.venv_pytorch/bin/python programs/ex003_kodak_vpcae_theis/ood_eval.py                      # order_017：評価（評価済みの条件は再計算しない．--sets で選択）
.venv_pytorch/bin/python programs/ex003_kodak_vpcae_theis/ood_figures.py                   # order_017：図と表
# order_018 の ex0031（D̃ = 384〜3072 の VP-CAE．Theis 構造，seed 0．ex003 の AE と予備実験の設定を使う）
.venv_pytorch/bin/python programs/ex0031_kodak_vpcae_theis_large_dt/large_dt.py check      # D̃ = 192 で ex003 と一致するかの確認
.venv_pytorch/bin/python programs/ex0031_kodak_vpcae_theis_large_dt/large_dt.py run        # V の学習と評価（評価済みの条件は飛ばす．--dts，--seeds で選択）
.venv_pytorch/bin/python programs/ex0031_kodak_vpcae_theis_large_dt/diagnosis.py multi_init # BCD の初期値 5 通りの比較（検証パッチ）
.venv_pytorch/bin/python programs/ex0031_kodak_vpcae_theis_large_dt/diagnosis.py noise      # 同じ大きさのガウスノイズとの比較（Kodak24）
.venv_pytorch/bin/python programs/ex0031_kodak_vpcae_theis_large_dt/plots.py               # 図と表
# order_019 の ex004（End-to-End 学習の VP-CAE．D̃ = 128，seed 0）
.venv_pytorch/bin/python programs/ex004_div2k_vpcae_e2e/evaluate.py baseline   # 比べる基準（2 段階の手順，μ なし）の作成と評価
.venv_pytorch/bin/python programs/ex004_div2k_vpcae_e2e/train.py --trial 500   # 試走（保存先は outputs/.../trial）
.venv_pytorch/bin/python programs/ex004_div2k_vpcae_e2e/train.py               # 本番の学習（中断後は同じコマンドで再開．finished.json があれば飛ばす）
.venv_pytorch/bin/python programs/ex004_div2k_vpcae_e2e/evaluate.py e2e        # 学習したモデル（最終と最良の重み）の評価
.venv_pytorch/bin/python programs/ex004_div2k_vpcae_e2e/evaluate.py ae_only    # 診断：学習した AE を量子化なしで評価（AE 自体の画質の上限）
.venv_pytorch/bin/python programs/ex004_div2k_vpcae_e2e/figures.py             # 図と表
# order_020 の ex0032（ex003 の AE を固定した表し方の比較）と ex005（ノイズを加えた AE）
.venv_pytorch/bin/python programs/ex0032_kodak_vpcae_structure/structure.py              # 12 条件（評価済みは飛ばす．--conds，--bpps で選択）
.venv_pytorch/bin/python programs/ex005_div2k_ae_noise/train.py --trial 500 --parallel 2  # 試走（保存先は outputs/.../trial）
.venv_pytorch/bin/python programs/ex005_div2k_ae_noise/train.py --parallel 2              # 追加学習（再開可能．finished.json または aborted.json があれば飛ばす）
.venv_pytorch/bin/python programs/ex005_div2k_ae_noise/evaluate.py                        # VP-CAE の評価（評価済みは飛ばす）
.venv_pytorch/bin/python programs/ex005_div2k_ae_noise/figures.py                         # 図と表
# order_021 の ex006（5 手法のビット反転への強さ．学習なし．結果がある手法は飛ばす）
.venv_pytorch/bin/python programs/ex006_kodak_bsc_2bpp/bitflip.py        # BER スイープ（--methods，--seeds，--images で選択）
.venv_pytorch/bin/python programs/ex006_kodak_bsc_2bpp/single_flip.py    # 1 ビットの反転の実験
.venv_pytorch/bin/python programs/ex006_kodak_bsc_2bpp/figures.py        # 図と表
# order_022 の ex007（Theis 構造の二値 CAE と VP-CAE の比較）
outputs/ex007_div2k_theis_binary_cae/run_train.sh                                         # 二値 CAE の学習（12 条件，並列数 1，約 5 日．中断後は同じコマンドで再開）
.venv_pytorch/bin/python programs/ex007_div2k_theis_binary_cae/evaluate.py --part all     # V の学習と Kodak24 の評価（評価済みは飛ばす）
.venv_pytorch/bin/python programs/ex007_div2k_theis_binary_cae/evaluate_best.py           # 検証 PSNR が最高の重みとの比較
.venv_pytorch/bin/python programs/ex007_div2k_theis_binary_cae/figures.py                 # 図と表
.venv_pytorch/bin/python programs/slides/make_ex007_figures_3seed.py                      # スライド用の棒グラフ
# order_028（ex007 に 0.75，1.5 bpp を追加．6 点の図と表は figures/rd6/ に分けて保存し，order_022 の 4 点の図は変更しない）
outputs/ex007_div2k_theis_binary_cae/run_train_add.sh                                     # 二値 CAE の学習（6 条件，約 2.5 日）と 2 手法の評価
.venv_pytorch/bin/python programs/ex007_div2k_theis_binary_cae/figures.py --rd6           # 6 点の表，学習曲線，復元画像
.venv_pytorch/bin/python programs/ex007_div2k_theis_binary_cae/evaluate_best.py --rd6     # 検証 PSNR が最高の重みとの比較
.venv_pytorch/bin/python programs/slides/make_ex007_rd6_figures.py                        # 6 点の曲線（スライド用の日本語版，論文用の英語版）
# order_030 の ex008（VP-CAE の Decoder の追加学習）
outputs/ex008_div2k_vpcae_decoder_ft/run_all.sh                                           # 試走 → 学習（約 15.4 時間，再開可能）→ Kodak24 の評価
.venv_pytorch/bin/python programs/ex008_div2k_vpcae_decoder_ft/figures.py                 # 図と表
# order_014 の発表スライド（図 → スライド → PDF）
.venv_pytorch/bin/python programs/slides/make_bp_ae_figures.py
.ai/pptx-render/.venv_render/bin/python programs/slides/build_bp_ae_slides.py
PYTHONPATH=.ai/pptx-render/programs .ai/pptx-render/.venv_render/bin/python -m pptx_renderer.cli slides/20261201_bp_ae/slides_bp_ae_20261201.pptx -o slides/20261201_bp_ae/slides_bp_ae_20261201.pdf
# 他のスライドも同じ手順（build_*.py の後に，slides/{発表日}/ の pptx を pptx_renderer.cli で PDF にする）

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
outputs/ex0015_div2k_bfr_cae_probe/p1_reencode/{b0_ber0.05,b0_ber0.1}/{seed}/   # result.json（検出指標，補正の軌跡，holdout の閾値），hist.npz，example.npz
outputs/ex0015_div2k_bfr_cae_probe/p2_detector/{b0_ber0.05,b0_ber0.1}_w{64,128}/{seed}/   # config.json，log.json，last_checkpoint.pth，best_model.pth，eval_div2k_valid.json
outputs/ex0015_div2k_bfr_cae_probe/p3_single_flip/{b0_ber0.05,b0_ber0.1,cae_ber0}/{seed}/   # result.json，per_flip.npz，examples.npz
outputs/ex0015_div2k_bfr_cae_probe/figures/order010_probe/   # 予備実験の図と表（visualize_result.ipynb の PROBE の設定）
outputs/ex0016_div2k_bfr_cae_c9/{method}/lc128_lr0.0001_ber{p}_bs32[_lam{λ}|_w{w}]/{seed}/   # order_011（method = bfr_cae_fixed_xor（B0），bfr_cae_c9，bfr_cae_c13）
    checkpoint_epoch{100,200}.pth                      # 100 / 200 エポック時点の完全なチェックポイント（スクリーニングのみの条件は 100 のみ）
    eval_div2k_valid_epoch{100,200}.json               # evaluate_valid.py の結果（mask_seed 0，Test BER 0〜0.10，DIV2K Validation 100 枚）
    recon_div2k_valid_epoch{100,200}.npz               # 代表画像（0801，0826，0851，0876）の中央 256 四方の復元（BER 0 / 0.05 / 0.1）
outputs/ex0016_div2k_bfr_cae_c9/code_snapshot/          # 基準コミット，差分，SHA-256，損失スケールの測定と発散の診断のスクリプト
outputs/ex0016_div2k_bfr_cae_c9/loss_scale_measurement.json，divergence_diagnosis2.txt   # λ の決定と発散の原因の切り分け
outputs/ex0016_div2k_bfr_cae_c9/figures/{order011_screening_ep100,order011_main_ep100,order011_main_ep200}/   # 学習曲線，BER スイープ，B0 との差，代表画像，要約表（visualize_result.ipynb の C9_CFG）
outputs/ex0017_div2k_bfr_cae_c10/{method}/lc128_lr0.0001_ber0.1_bs32/{seed}/   # order_012（method = bfr_cae_multi_xor（A），bfr_cae_c10（B），bfr_cae_c10_const（C）．ber0.1 は学習 BER の上限）
    checkpoint_epoch{100,200}.pth                      # 100 / 200 エポック時点の完全なチェックポイント
    eval_div2k_valid_epoch{100,200}[_cond{fixed0|fixed0.05|fixed0.1|reverse}].json   # Test BER 0〜0.10，mask_seed 0．接尾辞なしは真の p．FiLM 係数の表を含む
    recon_div2k_valid_epoch{100,200}[_cond…].npz      # 代表画像の復元
outputs/ex0017_div2k_bfr_cae_c10/code_snapshot/         # 基準コミット，差分，SHA-256（スクリーニング時と本実験時），学習時のコード
outputs/ex0017_div2k_bfr_cae_c10/{screening,main,eval_ep100,eval_ep100_main,eval_ep200_main}.{log,err}   # 学習と評価のログ
outputs/ex0017_div2k_bfr_cae_c10/figures/{order012_screening_ep100,order012_main_ep100,order012_main_ep200}/   # 学習曲線，BER スイープ，対応差（B−A，C−A，B−C），p のアブレーション，FiLM 係数，代表画像（visualize_result.ipynb の C10_CFG）
outputs/ex002_div2k_ae_binary_pattern/{ae,cae}/lr0.0001_bs32/0/   # order_013 の通常 AE と二値 CAE（config.json，log.json，checkpoint_epoch100.pth，best_model.pth，last_checkpoint.pth）
outputs/ex002_div2k_ae_binary_pattern/features/            # features.pt（学習用 179,200 本，held-out 20,000 本，抽出元），stats.json（チャネル別の平均・分散，二乗ノルムの分布）
outputs/ex002_div2k_ae_binary_pattern/bp_ae/{tag}/lam{λ'}/  # patterns.pt（V，λ，s，tol），A_train.npz（packbits），history.json（反復ごとの記録），summary.json
    # tag = main（本条件），main_v0.0156（補助条件），prelim_*（予備実験．初期化の比較）
outputs/ex002_div2k_ae_binary_pattern/eval/{condition}.json   # 画像ごとの値と平均（ae，cae，bp_{tag}_lam{λ'}，ex001_cae_s{0,1,2}）
outputs/ex002_div2k_ae_binary_pattern/recon/{condition}/{画像名}.png   # Validation 100 枚の復元画像（ex001 の CAE は保存しない）
outputs/ex002_div2k_ae_binary_pattern/timing_warm.json      # GPU を温めた状態での符号化・復号・BCD の時間
outputs/ex002_div2k_ae_binary_pattern/figures/order013_quantitative/   # 学習曲線，交互最適化，λ' との関係，散布図，手法の比較，summary.csv，prelim_init_comparison.csv（visualize_result.ipynb の BP_CFG）
outputs/ex002_div2k_ae_binary_pattern/figures/qualitative/  # representatives.json（事前選定），side_by_side/，lambda_sweep/，zoom（PNG と PDF）
outputs/ex002_div2k_ae_binary_pattern/figures/order015_vpcae/{en,ja}/   # 手法名を VP-CAE に変更した図（en：notebook の解析図と拡大比較図，ja：スライド用の図）．PNG と PDF
outputs/ex002_div2k_ae_binary_pattern/figures/slides/       # 発表スライド用の図，代表画像の拡大，numbers.json（スライドに載せた数値）
outputs/ex002_div2k_ae_binary_pattern/code_snapshot/        # 基準コミット，git status，各段階の SHA-256 とコード
outputs/ex002_div2k_ae_binary_pattern/{train,prelim,main,qualitative}.log   # 学習・予備実験・本実験・図の作成のログ
outputs/ex003_kodak_vpcae_theis/ae_{theis,3layer}/lr0.0001_bs32/{seed}/   # order_016 の AE（config.json，log.json，train.log，checkpoint.pth，best_model.pth，final_model.pth，finished.json，ae_only_eval.json）
outputs/ex003_kodak_vpcae_theis/prelim/                    # results.csv，choice.json（予備実験で選んだ V の設定），check.json（学習した AE での確認）
outputs/ex003_kodak_vpcae_theis/features/                  # 学習特徴量（AE ごとに 100,000 本）
outputs/ex003_kodak_vpcae_theis/vpcae_{theis,3layer}/Dt{D̃}/{seed}/   # patterns.pt（V，μ，tol），history.json，summary.json，kodak/（per_image.csv，bits/*.bin，recon/*.png），valid/per_image.csv
outputs/ex003_kodak_vpcae_theis/checks/verify_reproduction.json   # 再現実装との一致の確認
outputs/ex003_kodak_vpcae_theis/figures/                   # figure4_vpcae_{paper,ours}[_wide]，figure5_vpcae_{画像名}[_full]，figure5_selection.json，learning_curves.png，prelim_settings.png，tables/
outputs/ex003_kodak_vpcae_theis/{train_main,prelim,check,run,figures,pipeline}.log   # 各段階のログ
outputs/ex003_kodak_vpcae_theis/ood/{セット}/{arch}/{seed}/   # order_017：per_image.csv，recon/（seed 0 のみ）．ood/summary.csv，ood/figures/ に要約と図
datasets/ex003_kodak_vpcae_theis/ood/{shapes,synla,noise}/   # order_017：評価セット（manifest.json に出所，利用条件，SHA-256）．datasets/raw/synla_plus/ に取得した SYNLA Plus
outputs/ex0031_kodak_vpcae_theis_large_dt/vpcae_theis/Dt{D̃}/{seed}/   # order_018：patterns.pt，history.json，summary.json，kodak/（per_image.csv（rel_err を含む），recon/*.png）
outputs/ex0031_kodak_vpcae_theis_large_dt/check_dt192/      # order_018：D̃ = 192 での ex003 との一致の確認（check.json）
outputs/ex0031_kodak_vpcae_theis_large_dt/diagnosis/        # order_018：multi_init.csv，noise_per_image.csv，noise_summary.csv
outputs/ex0031_kodak_vpcae_theis_large_dt/figures/          # order_018：fig_rel_err_vs_dt，fig_quality_vs_dt，fig_psnr_vs_rel_err，fig_multi_init，fig_recon_large_dt，table_large_dt.csv
outputs/ex0031_kodak_vpcae_theis_large_dt/{check,run,diag_multi_init,diag_noise,figures}.log   # 各段階のログ（*_tqdm.out は進捗バーの生ログで Git の追跡外）
outputs/ex004_div2k_vpcae_e2e/two_stage/Dt128/0/          # order_019：比べる基準（patterns.pt，history.json，summary.json，kodak/）
outputs/ex004_div2k_vpcae_e2e/trial_500/                   # order_019：試走（500 更新）
outputs/ex004_div2k_vpcae_e2e/e2e/Dt128_beta0.25_lr0.0001_bs32/0/   # order_019：config.json，log.json，train.log，checkpoint.pth，best_model.pth，final_model.pth，eval_{final,best}/（summary.json，ae_only.json，kodak/）
outputs/ex004_div2k_vpcae_e2e/figures/                     # order_019：fig_learning_curve，fig_rel_err，fig_stability，fig_ae_vs_vpcae，fig_recon，table_comparison.csv
outputs/ex004_div2k_vpcae_e2e/{baseline,trial,e2e_run,e2e_eval,ae_only,figures}.log   # 各段階のログ（*_tqdm.out は進捗バーの生ログ）
outputs/ex0032_kodak_vpcae_structure/{条件}/bpp{1,2}/0/   # order_020：codec.pt，summary.json，kodak/（per_image.csv，recon/）
outputs/ex005_div2k_ae_noise/ae_noise/rho{ρ}_lr1e-05_bs32/0/   # order_020：config.json，log.json，train.log，checkpoint.pth，best_model.pth，final_model.pth，aborted.json（aborted_v1.json は規則の変更前の停止）
outputs/ex005_div2k_ae_noise/vpcae/rho{ρ}_{final,best}/   # order_020：features.pt，ae_only.json，{single,multistage_S2}/bpp2/0/
outputs/ex005_div2k_ae_noise/figures/                     # order_020：table_all.csv，fig_rd_psnr，fig_rd_ssim，fig_ex005_curves，fig_recon
outputs/ex006_kodak_bsc_2bpp/{手法}/{seed}/               # order_021：sweep.csv，summary.csv，meta.json，single_flip.csv（seed 0），examples/ と single_examples/（復元画像．Git の追跡外），vpcae/0/patterns.pt
outputs/ex006_kodak_bsc_2bpp/figures/                     # order_021：table_sweep.csv，table_single_flip.csv，fig_ber_*，fig_single_flip，fig_vp_bits，fig_recon_*，fig_single_diff
outputs/ex006_kodak_bsc_2bpp/{bitflip,single_flip}.out    # order_021：進捗バーを含む実行ログ（Git の追跡外）
outputs/ex007_div2k_theis_binary_cae/binary_cae/C{C}_lr0.0001_bs32/{seed}/  # order_022：final_model.pth，best_model.pth，log.json，finished.json，kodak/（最後の重み），kodak_best/（最高の重み）
outputs/ex007_div2k_theis_binary_cae/vpcae/Dt{D̃}/{seed}/  # order_022：patterns.pt，summary.json，kodak/
outputs/ex007_div2k_theis_binary_cae/figures/             # order_022：table_rd.csv，table_per_seed.csv，table_final_vs_best.csv，fig_rd_*，fig_recon_* など．slides/ は発表用
outputs/ex007_div2k_theis_binary_cae/figures/rd6/         # order_028：0.75，1.5 bpp を加えた 6 点の図と表．slides/ は日本語，paper/ は英語
outputs/ex008_div2k_vpcae_decoder_ft/decoder_ft/Dt128_lr0.0001_bs32/0/  # order_030：final_model.pth，log.json，kodak_{before,final,best}/
```

## 文書・設定ファイルと Git 管理

- 作業報告は `.reports/report_{n:03}.md`，作業指示は `.orders/order_{n:03}.md` に保存する．
- `.reports/report_008.md` は追加技術（Residual Block，ビット反転感度正則化，誤り局所化正則化，潜在コンテキスト復号，誤り耐性型 VQ）の先行研究調査と実験計画であり，実装・学習は伴わない．
- `.reports/report_009.md` は改良候補 α の広範な探索（14 候補の比較，先行研究との対応，優先順位付きの 8 案，学習を伴わない予備実験 P1〜P3 の提案）であり，実装・学習は伴わない．
- `.reports/report_010.md` は予備実験 P1〜P3 の結果である（DIV2K Validation で判断し，Kodak24 は不使用）．
  - P1（再符号化）は学習なしで反転を高い精度で検出した（ROC-AUC 0.96〜0.98）．τ = 0.7 の 1 回の補正で PSNR が +0.09〜+0.64 dB 改善した（BER 0.05〜0.1）．反復による上積みは無く，BER 0 では −0.03 dB の誤補正が生じた．
  - P2（潜在のみを入力とする検出器）は ROC-AUC 0.75〜0.79 に留まり，8 run 中 3 run の学習が崩壊した．
  - P3（単一ビット反転）では，誤差の約 80% が 8×8 ブロックの外に出るが，5×5 ブロック内に 99.6% が収まった．広がりは劣化と無相関であった．
  - 判断：C3 は条件付きで採用，C2 は現形では不採用，C8 は保留．
- `.reports/report_011.md` は C9（クリーン経路の Decoder 中間特徴を教師とする自己蒸留）と対照 C13（2 項損失の重み）の結果である（DIV2K Validation で判断し，Kodak24 は不使用）．
  - 定義どおりの C9 は λ = 0.03〜0.3 で全て発散した．λ = 0.003 のみ学習が完了した．
  - Train BER 0.05 では，C9 は 200 エポック・3 seed の全てで B0 を上回った（PSNR +0.28 dB，BER 0 でも +0.30 dB）．
  - Train BER 0.1 では，3 seed 中 2 seed で 100 エポック以降に特徴距離が増大し，B0 を下回った（−0.16 dB）．
  - C13（w = 0.7）は seed 間のばらつきが大きく，B0 との差は一貫しなかった．
  - 判断：C9 は現形では不採用（条件付きで継続検討）．
- `.reports/report_012.md` は C10（BSC の設定 BER p を FiLM で Decoder に条件入力する oracle 実験）の結果である（DIV2K Validation で判断し，Kodak24 は不使用）．
  - 200 エポック・3 seed で，B（C10）は A（複数 BER で学習した B0）を全 seed・全 BER で上回った（PSNR +0.80〜+0.90 dB）．
  - ただし，同じ構造で入力を定数とした C も A を +0.57 dB 上回り，p を入力した固有の寄与（B − C）は +0.26 dB（seed により +0.09〜+0.51 dB）に留まった．
  - Decoder に誤った p を与えると最大 2.3 dB 低下し，B は p を利用していた．
  - 判断：C10 は保留（BER 推定器は実装しない）．
- `.reports/report_013.md` は BP-AE（通常 AE の特徴量をベクトルパターンの二値の和で近似する方式）の実現性の検証である（seed 0，DIV2K Validation，Kodak24 は不使用）．
  - 2 bpp での PSNR は，通常 AE 25.76 dB，二値 CAE 24.25 dB である．BP-AE は，主条件（V の初期値を学習特徴量の 1/8）で λ' = 0 のとき 23.70 dB であり，λ' の増加とともに低下した（λ' = 0.1 で 12.38 dB）．
  - V の初期値を学習特徴量の 2/128 とした補助条件（λ' = 0）は 25.27 dB であり，100 枚全てで二値 CAE を上回った（平均 +1.02 dB）．
  - BP-AE の結果は V の初期値に強く依存し，BCD による符号化は Encoder の約 270〜350 倍の時間を要した．AE と CAE は 100 エポックで未収束である．
- `.reports/report_014.md` は order_013 の発表スライド（10 分発表，本編 14 枚と付録 3 枚）の作成記録であり，構成，作成方法，未解決の事項（発表者の氏名，PowerPoint での表示の未確認）を記載している．
- スライドの作成には，pptx-render の仮想環境 `.ai/pptx-render/.venv_render`（python-pptx，latex2mathml，mathml2omml を含む）を用いる．
- `.reports/report_015.md` は，BP-AE の表示名を VP-CAE に変更したグラフ（英語版と日本語版）の作成記録である．数値は変更していない．
- 研究室で共通の規約は `.ai/ai-dev-kit/`，本プロジェクトの規約は `CLAUDE.md` に置く．ai-dev-kit の規約をコピーした `.claude/skills/` の 4 つの skill（order_023，order_024）は，内容の重複と更新の反映漏れを避けるため削除した（order_034．commit d537f20 から復元できる）．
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
`outputs/ex0016_div2k_bfr_cae_c9/` の本実験の seed 0 は，スクリーニングの run を同じディレクトリで 100 エポックから再開したものであり，seed 1，2 は中断せずに 200 エポック学習したものである．上記の理由により，seed 0 の 101 エポック以降のデータ拡張の実現値は中断しなかった場合と異なる．100 エポック時点の状態は `checkpoint_epoch100.pth` と `eval_div2k_valid_epoch100.json` に残している（`best_model.pth`，`last_checkpoint.pth`，`log.json` は 200 エポックの学習で更新されている）．
`outputs/ex0017_div2k_bfr_cae_c10/` も同様に，本実験の seed 0 はスクリーニングの run を 100 エポックから再開したものであり，seed 1，2 は中断せずに 200 エポック学習したものである．
