# order_002：DIV2K公式Validationの導入と評価データの分離

## 目的

BFR-CAE実験基盤にDIV2K公式Validation（HR，100枚）を導入し，Kodak（24枚）を最終評価専用にする．CAEとBFR-CAEに同じデータ分割方針を適用する．

## 作業内容

1. `programs/ex001_div2k_bfr_cae/` の現在のデータ読み込み，学習，Scheduler，bestモデル選択，評価CLIを確認する．
2. 次の分割に対応する．
   - Train：DIV2K公式Train HR（800枚）
   - Validation：DIV2K公式Validation HR（100枚）
   - Test：Kodak（24枚）
3. Validationのパスを設定・CLIから指定可能にする．実データが未配置なら，必要なディレクトリ名と取得・配置手順を明示する．公式配布元以外のデータを勝手に代用しない．
4. 学習中の検証損失，`ReduceLROnPlateau`，bestモデル選択をDIV2K Validationに基づかせる．Kodakをこれらの処理から切り離す．
5. CAEとBFR-CAEの学習目的関数，Optimizer，Schedulerのハイパーパラメータ，BSCのForward／Backward，BERの抽出方式，モデル構造は変更しない．Validation時の反転マスクは再現可能な方式で固定する．
6. Kodakは学習完了後の独立した評価CLIからのみ使用する．評価結果に，使用したチェックポイント（last／best），データ分割，設定を記録する．
7. READMEと実行例を必要な範囲で更新する．

## 検証

- Train／Validation／Testのファイル数と重複の有無を確認する．可能なら公式のファイル名・ハッシュも照合する．
- Validationに対してBackward／Optimizer更新が発生しないことをテストする．
- 学習中のSchedulerとbestモデル選択がKodakに依存しないことをテストする．
- 同じ設定・seed・チェックポイントでValidationの結果が再現することを確認する．
- 既存のCAE・BFR-CAEの主要演算テストが引き続き通過することを確認する．
- 実データが揃っていれば短時間のスモークテストを実施する．揃わなければ合成データによる機能テストまでとし，実データ検証は未実施と明記する．

## 制約

- 今回はデータ分割と学習時の検証・評価経路の修正に限定する．大規模学習やBERスイープの本格的な再実験は行わない．
- 既存参照リポジトリ `../autoencoder/` は変更しない．
- BSCの勾配方式の変更，損失関数の変更，モデル改良は行わない．
- 既存の実験結果を上書きせず，新しい評価プロトコルと旧プロトコルを区別する．
- `report_001.md` で確認された仕様や問題点について，今回の範囲外は変更せず記録する．

## 完了条件

- 公式Train／Validation／Kodakの役割が設定と実行経路で明確に分離されている．
- Kodakが学習率調整・bestモデル選択に使われないことがテストで確認できる．
- CAEとBFR-CAEの学習が新しいValidation構成で実行可能である．
- 実施したテスト，未確認事項，次に必要な作業が `report_002.md` に記録されている．

---

## AIエディタによる解釈（作業開始時に追記）

- DIV2K 公式 Validation HR（100 枚）は本環境に無かったため，公式配布元（https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip）から取得し，`datasets/raw/DIV2K_valid_HR/` に展開する．他プロジェクトにあった 512px 版（`robust-turbo-ddcm`）は公式 HR ではないため使わない．
- Train に使っている `../test01` 由来の DIV2K_train_HR が公式と同一であることを確認するため，公式 `DIV2K_train_HR.zip` も取得し，ファイル単位の SHA-256 で照合する．
- 新しい評価プロトコルを `div2k_official_val` と呼び，出力先を `outputs/ex0011_div2k_bfr_cae_div2kval/`（ex001 の軽微な変更）とする．旧プロトコル（検証 = Kodak）の `outputs/ex001_div2k_bfr_cae/` は変更しない．
- 旧来の `--val-source kodak` / `div2k_split` は，Kodak を学習経路から切り離すため削除する．
- このリポジトリには README が無いため，`document.md` と各 CLI の docstring の実行例を更新する．
