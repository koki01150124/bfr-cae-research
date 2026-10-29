# report_002：DIV2K 公式 Validation の導入と評価データの分離

## 1. 概要

BFR-CAE の実験基盤に DIV2K 公式 Validation HR（100 枚）を導入し，データの役割を次のように分離した．
これを新しい評価プロトコル `div2k_official_val` とする．

| 役割 | データ | 使用箇所 |
| :---: | :---: | :--- |
| Train | DIV2K 公式 Train HR（0001–0800.png，800 枚） | `train.py` の学習 |
| Validation | DIV2K 公式 Validation HR（0801–0900.png，100 枚） | `train.py` の検証損失，ReduceLROnPlateau，best モデルの選択 |
| Test | Kodak（kodim01–24.png，24 枚） | 学習後の `evaluate.py` のみ |

CAE と BFR-CAE の目的関数，Optimizer，Scheduler のハイパーパラメータ，BSC の Forward と Backward，BER の抽出方式，モデル構造は変更していない．
同じ seed での学習損失が order_001 の値と一致すること，既存実装との数値比較の結果が変わらないことを確認した（4.4 節）．
テストは 47 件すべて通過した．
DIV2K の公式 Train・Validation の zip とのハッシュ照合，および 3 手法のスモーク学習（5 エポック）と Kodak 評価も完了した．

## 2. 変更内容

### 2.1 データの取得と配置

- DIV2K 公式 Validation HR は本環境に無かったため，公式配布元 https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip から取得し，`datasets/raw/DIV2K_valid_HR/` に展開した．zip の CRC 検査で異常はなかった．別プロジェクト（`robust-turbo-ddcm`）にあった 512px 版の DIV2K Validation は，公式の HR 版ではないため使っていない．
- 学習に使っている DIV2K Train HR（`../test01` へのシンボリックリンク）が公式データと同一かを確認するため，公式の `DIV2K_train_HR.zip` も取得して照合した（4.1 節）．
- zip は `datasets/download/` に保存した（約 3.8 GB，Git 管理外）．

### 2.2 プログラム

| ファイル | 変更内容 |
| :---: | :--- |
| `data.py` | `DIV2K_TRAIN_DIR`，`DIV2K_VALID_DIR`，`KODAK_DIR` を分けて定義した．`list_div2k` は，ディレクトリが未配置の場合に公式 URL と配置先を示して例外を送出する．limit を指定しない場合に枚数が公式（800 / 100 枚）と異なるときも例外を送出する．Validation の前処理は，画像中央を一辺が 8 の倍数となる最大サイズに切り出す決定論的な処理とした（`--val-crop` で固定サイズも指定可能）．旧来の `val_source`（`kodak` / `div2k_split`）と `train_test_split` による分割は削除した．`load_dataloader` は Kodak を読み込まない |
| `train.py` | `--div2k-train-dir`，`--div2k-valid-dir`，`--val-crop` を追加した．`config.json` に `protocol` と `data_split`（Train / Validation の枚数，ディレクトリ，先頭と末尾のファイル名）を記録する．`last_checkpoint.pth` に `best_epoch`，`best_val_loss`，`protocol` を保存する．既存の run ディレクトリが別プロトコルまたは別設定（エポック数と `num_workers` 以外）の場合は，上書きせずに例外を送出する．保存済みのチェックポイントで Validation を再計算する `validate_checkpoint` を追加した．出力先の既定値は `outputs/ex0011_div2k_bfr_cae_div2kval/` とした |
| `evaluate.py` | 結果 JSON に，使用したチェックポイント（last / best，パス，エポック，best_val_loss），`protocol`，`data_split`，Test の画像一覧，`mask_seed`，`ber_list`，学習設定の全体を記録する．既存の `eval_kodak_{which}.json` は，`--overwrite` を指定しない限り上書きしない |
| `check_data.py`（新規） | 各セットの枚数，ファイル名，SHA-256，セット間の内容の重複，公式 zip との一致を照合し，`data_manifest.json` に保存する |
| `visualize_result.ipynb` | 旧プロトコルと新プロトコルの両方を描画対象にした |
| `document.md` | データの役割，取得手順，実行例，出力ファイルの説明を更新した．このリポジトリには README が無いため，`document.md` を更新対象とした |

### 2.3 旧プロトコルとの区別

order_001 の結果（検証 = Kodak）は `outputs/ex001_div2k_bfr_cae/` にそのまま残し，プロトコル名を `legacy_kodak_val` として扱う．
新プロトコルの結果は `outputs/ex0011_div2k_bfr_cae_div2kval/` に保存する．
旧プロトコルの出力先に対して新しいコードで `train.py` を実行すると，`別プロトコル（legacy_kodak_val）の結果であり上書きしない` という例外で停止することを実データで確認した．
本作業の前後で，`outputs/ex001_div2k_bfr_cae/` の配下で更新されたファイルは 0 件だった．

## 3. 検証時の反転マスクと前処理

Validation の反転マスクは，order_001 と同じく，各エポックの開始時に `val_mask_seed`（既定値 1234）で初期化した乱数生成器から画像順に生成する．
このため，全エポック・全モデルで同じマスク列になる．
Validation の BER は，参照実装の `TEST_BER` と同じく `train_ber_max` である．
Validation の画像は，DIV2K HR の高さ（例：1404）が 8 の倍数とは限らないため，中央を 8 の倍数に切り出した画像全体を用いる（例：2040×1404 は 2040×1400 になる）．
検証は RTX 3090 で 1 エポックあたり約 7 秒，ピークの VRAM は約 750 MB だった．

## 4. 検証結果

### 4.1 データ分割の照合

`check_data.py` の結果を以下に示す（`outputs/ex0011_div2k_bfr_cae_div2kval/data_manifest.json`）．

| 項目 | 結果 |
| :---: | :--- |
| Train | 800 枚，ファイル名は 0001–0800.png と一致 |
| Validation | 100 枚，ファイル名は 0801–0900.png と一致 |
| Test | 24 枚，ファイル名は kodim01–24.png と一致 |
| セット間の内容の重複（SHA-256） | Train–Validation：0，Train–Test：0，Validation–Test：0 |
| セット内の重複 | いずれも 0 |
| 公式 Train zip との照合 | 800 / 800 ファイルがバイト単位で一致（zip の SHA-256：`9d0b9c46…f0f6c335`） |
| 公式 Validation zip との照合 | 100 / 100 ファイルがバイト単位で一致（zip の SHA-256：`20dd31fd…0489900fc`） |

DIV2K の配布元は zip のハッシュを公開していないため，zip そのものの真正性は，公式 URL から HTTPS で取得したことに依拠する．
Kodak には照合できる公式のハッシュが無いため，確認したのはファイル名と枚数（およびセット間の重複がないこと）のみである．

### 4.2 テスト

`.venv_pytorch/bin/python -m pytest tests -q` の結果は **47 件すべて通過**（スキップ 0 件，約 8 秒）である．
order_002 で追加・変更したテストを以下に示す．

| テスト | 確認内容 |
| :---: | :--- |
| `test_official_split_counts_names_and_no_overlap` | 実データで，Train 800，Validation 100，Kodak 24 のファイル名が公式と一致し，Train と Validation に重複がないこと |
| `test_real_shapes` | 実データで，学習パッチが (3,128,128)，Validation が 8 の倍数のフル解像度画像，Kodak が全体画像であること |
| `test_missing_dir_shows_official_instructions`，`test_count_mismatch_raises_without_limit` | 未配置の場合や枚数が異なる場合に，公式 URL を示して例外を送出すること |
| `test_center_crop_multiple_of_8` | 2040×1404 が 2040×1400 に切り出され，前処理が決定論的であること |
| `test_dataloader_never_reads_kodak` | `list_kodak` と `kodak_dataset` を呼ぶと失敗するように置き換えても，`load_dataloader` が動作すること |
| `test_validation_has_no_backward_or_update` | 検証の `epoch` の前後でパラメータが変わらず，全パラメータの `grad` が None のままで，順伝播が勾配無効で実行されること（CAE / BFR-CAE） |
| `test_scheduler_and_best_use_div2k_valid_only` | Kodak の読み込みを禁止した状態で学習が完了すること．`ReduceLROnPlateau.step` に渡された値の列が，ログの DIV2K Validation 損失（エポック 1 以降）と一致すること．Adam の更新回数が学習バッチ数 × エポック数と一致し，検証での更新が 0 回であること．`best_epoch` と `best_val_loss` が Validation 損失の最小値と一致すること（CAE / BFR-CAE 一様） |
| `test_validation_reproducible_from_checkpoint` | last と best のチェックポイントから再計算した Validation の値が，学習時のログと一致し，再実行でも一致すること |
| `test_same_seed_same_validation_log` | 同じ設定と seed で 2 回学習すると，Validation のログが完全に一致すること |
| `test_refuses_legacy_or_different_config` | 旧プロトコルや設定の異なる run ディレクトリを上書きしないこと．エポック数の延長による再開は許可されること |
| `test_evaluate_records_checkpoint_and_refuses_overwrite` | 評価 JSON に last / best とそのエポック，プロトコル，分割，Test の画像一覧，学習設定が記録され，既存の結果を上書きしないこと |
| `test_train_module_has_no_kodak_reference` | `train.py` が Kodak の関数やパスを import していないこと |

order_001 の主要演算テスト（二値化と Clip の STE，BSC，形状，bpp，損失，勾配経路，BER の抽出，保存と復元）は変更せずにすべて通過した．

### 4.3 スモーク学習と Kodak 評価

| 項目 | 値 |
| :---: | :--- |
| 手法 | `cae`，`bfr_cae_fixed`，`bfr_cae_uniform` |
| Train | DIV2K 公式 Train の先頭 128 枚（`train_limit=128`） |
| Validation | DIV2K 公式 Validation の全 100 枚 |
| 条件 | C=128（2 bpp），$`p_{\max}=0.1`$，バッチ 16，学習率 $`10^{-4}`$，5 エポック，seed 0 |
| 実行時間 | 3 run で合計 2 分 44 秒，DRAM の最大使用量は約 1.9 GB |

![loss](../outputs/ex0011_div2k_bfr_cae_div2kval/figures/curve_loss.png)

上図の横軸はエポック，縦軸は各手法の目的関数（対数軸）であり，破線が学習，実線が DIV2K Validation である．
3 手法とも，Validation 損失は約 0.227（学習前）から 0.021〜0.027 まで単調に低下した．
5 エポックでは Scheduler による学習率の減衰は発生せず，best は 3 手法ともエポック 5 だった．
NaN や Inf は発生しなかった．

チェックポイントから Validation を再計算した結果を以下に示す（`outputs/ex0011_div2k_bfr_cae_div2kval/validation_reproducibility.json`）．
3 手法の last と best のいずれでも，loss，MSE(X, X̂)，MSE(X, X̃)，MSE(X̂, X̃) の再計算値は学習時のログと完全に一致し（最大絶対誤差 0），2 回の再計算の結果も同一だった．

学習後に `evaluate.py` で Kodak を評価した（last と best の両方）．
評価 JSON には，使用したチェックポイントとエポック（例：best はエポック 5，best_val_loss = 0.02685），プロトコル，Validation の分割（100 枚，0801.png–0900.png），Test の 24 枚の画像一覧が記録された．
以下の値は 5 エポックのスモーク学習によるものであり，性能比較に用いるものではない．

| 手法 | BER | PSNR [dB] | MS-SSIM | MSE(X̂, X̃) |
| :---: | :---: | :---: | :---: | :---: |
| cae | 0 / 0.1 | 18.22 / 17.90 | 0.582 / 0.547 | 0 / 0.00206 |
| bfr_cae_fixed | 0 / 0.1 | 16.78 / 16.83 | 0.577 / 0.550 | 0 / 0.00181 |
| bfr_cae_uniform | 0 / 0.1 | 16.90 / 16.98 | 0.581 / 0.553 | 0 / 0.00192 |

### 4.4 学習経路と演算が変わっていないことの確認

- エポック 1 の学習損失は，cae が 0.164342，bfr_cae_fixed が 0.167066，bfr_cae_uniform が 0.166414 であり，order_001 で同じ seed・同じ学習データ（先頭 128 枚，バッチ 16）を使った場合の値と 6 桁まで一致した．エポック 1 の更新は検証データに依存しないため，学習経路（データ拡張，BER の抽出，損失，更新）が変わっていないことを示す．
- `compare_reference.py` を再実行した（`outputs/ex0011_div2k_bfr_cae_div2kval/reference_comparison/result.json`，参照 SHA `769153bd6aac2a4124cd93e85f05186cce64075b`）．初期値，順伝播，BSC，損失，勾配，1 エポックの学習後のパラメータの最大絶対誤差は 0，評価値の最大差は $`8.8 \times 10^{-7}`$ dB（PSNR のみ）であり，order_001 と同じ結果だった．

## 5. 範囲外のため変更していない事項（report_001 からの引き継ぎ）

以下の点は，今回の範囲外として変更していない．

1. **BFR-CAE の BER 抽出方式**：README には一様抽出と書かれているが，Notebook で BFR-CAE とされているのは BER 固定の `bitflip_fixed` である．引き続き `bfr_cae_fixed` と `bfr_cae_uniform` の両方を残している．
2. **BSC の勾配**：`|ẑ − m|` の実装により，p=0.1 では潜在ビットの約 54% で反転経路の勾配が 0 になり，約 5% で符号が反転する．
3. **Validation の BER**：参照実装の `TEST_BER = TRAIN_BER_MAX` に従い，Validation の BER は `train_ber_max` に固定している．`bfr_cae_uniform` の Validation 損失も BER = $`p_{\max}`$ での平均損失であり，学習時の BER 分布（$`U[0, p_{\max}]`$）とは異なる．

## 6. 未確認事項と次に必要な作業

### 6.1 未確認事項

- Kodak のファイルが，参照実験で使ったファイルや公開されている配布物と同一であることは，ハッシュでは確認していない．確認したのは枚数，ファイル名，および DIV2K との重複がないことのみである．
- フル規模（DIV2K 800 枚，バッチ 32，50 エポック）で新しい構成を使った学習は実施していない．Scheduler による学習率の減衰と best の選択が，実際の学習中に DIV2K Validation に基づいて動作することは，合成画像を用いたテスト（patience=0）では確認したが，実データの学習では 5 エポックのため発生していない．
- 旧プロトコル（検証 = Kodak）を新しいコードで再現する経路は削除した．旧プロトコルの再現が必要な場合，order_001 の時点のコードは Git にコミットされていないため，`outputs/ex001_div2k_bfr_cae/*/config.json` の設定から復元する必要がある．

### 6.2 次に必要な作業

- 新しいプロトコルで，参照実験と同じ規模の学習（DIV2K 800 枚，バッチ 32，50 エポック，C ∈ {128, 640}，$`p_{\max}`$ のスイープ，複数 seed）を行い，Kodak で last と best を評価する．1 run あたり，学習約 25 ステップと Validation 約 7 秒がエポックごとにかかるため，事前に 1 run の所要時間と VRAM を測定して並列数を決める．
- BER 抽出方式（fixed / uniform）を確定する．BFR-CAE の Validation 損失に使う BER（現在は $`p_{\max}`$ に固定）を，学習時の BER 分布と揃えるかどうかも判断する．
- BSC の勾配方式を維持するか変更するかを判断する．
- Kodak の入手元とハッシュを記録する．
- 現在の状態を Git にコミットし，プロトコルの変更履歴を追跡できるようにする．
- `tokens.json` が無いため，`.ai/ai-agent/` による次の Order の自動生成は引き続き実行できない．
